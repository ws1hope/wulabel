//! 外部模型导入、用现在的数据重新评估、误报测试。都是一次性的 worker 任务。

use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{ChildStdin, Stdio};
use std::sync::Mutex;

use rusqlite::params;
use serde::Deserialize;

use crate::dataset::{self, ExportOptions, Format};
use crate::db;
use crate::error::{msg, AppResult};
use crate::project::Project;
use crate::runtime::Runtime;
use crate::training::{self, EXTERNAL};
use crate::t;

/// 跑一个一次性的 worker 命令：stdout 每行 JSON 事件交给 on_event；出错时带上 worker 报的错误信息。
/// on_stdin 拿到子进程的标准输入（误报测试用来发停止命令）
pub fn worker_events(
    rt: &Runtime,
    args: &[&str],
    on_event: &mut dyn FnMut(&serde_json::Value),
    on_stdin: Option<&dyn Fn(Option<ChildStdin>)>,
) -> AppResult<()> {
    let mut c = rt.worker(args)?;
    c.stdin(if on_stdin.is_some() { Stdio::piped() } else { Stdio::null() })
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    let mut child = c.spawn().map_err(|e| msg(t!("无法启动 worker：{e}", e = e)))?;
    if let Some(f) = on_stdin {
        f(child.stdin.take());
    }
    let out = child.stdout.take().unwrap();
    let err = child.stderr.take().unwrap();
    let tail = Mutex::new(String::new());
    let mut error: Option<String> = None;
    std::thread::scope(|s| {
        s.spawn(|| {
            let mut buf = String::new();
            let _ = BufReader::new(err).read_to_string(&mut buf);
            *tail.lock().unwrap() = buf;
        });
        for line in BufReader::new(out).lines().map_while(Result::ok) {
            let Ok(v) = serde_json::from_str::<serde_json::Value>(line.trim()) else { continue };
            if v["type"] == "error" {
                error = v["msg"].as_str().map(String::from);
            }
            on_event(&v);
        }
    });
    if let Some(f) = on_stdin {
        f(None);
    }
    let status = child.wait()?;
    if let Some(e) = error {
        return Err(msg(e));
    }
    if !status.success() {
        let t = tail.lock().unwrap();
        let lines: Vec<&str> = t.lines().filter(|l| !l.trim().is_empty()).collect();
        return Err(msg(t!("worker 异常退出：{e}", e = lines[lines.len().saturating_sub(4)..].join("\n"))));
    }
    Ok(())
}

// ---------- 外部 ONNX 模型 ----------

/// 识别 ONNX 模型的格式、类别名、输入尺寸（worker 的 onnx-info 原样返回）
pub fn inspect_onnx(rt: &Runtime, path: &str) -> AppResult<serde_json::Value> {
    if !Path::new(path).is_file() {
        return Err(msg(t!("模型文件不存在")));
    }
    let mut info = None;
    worker_events(rt, &["onnx-info", path], &mut |v| {
        if v["type"] == "onnx" {
            info = Some(v.clone());
        }
    }, None)?;
    info.ok_or_else(|| msg(t!("读不出模型信息")))
}

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ExternalModel {
    /// 显示名
    pub name: String,
    /// yolov8 / yolov5 / yolo_e2e / yolox / rtdetr / detr / wulabel
    pub kind: String,
    /// 模型的类别名（按模型里的顺序）；可以改成项目里的类别名来对应
    pub classes: Vec<String>,
    pub img_size: u32,
    /// 模型的任务（detect / segment / pose / classify），识别模型时得到；不传时按目标检测
    #[serde(default)]
    pub task: Option<String>,
    /// 关键点模型每个目标的关键点数和每点维度 [K, 2 或 3]
    #[serde(default)]
    pub kpt_shape: Option<Vec<u32>>,
    /// 只用这些类别（模型类别序号），为空表示全用
    #[serde(default)]
    pub use_classes: Option<Vec<usize>>,
}

/// 导入外部模型：复制到 runs/ 下，记一条训练记录（engine = external），之后就能像训练出的模型一样用来预标注、体检、评估
pub fn import_onnx(p: &Project, path: &str, m: &ExternalModel) -> AppResult<i64> {
    // 多标签分类项目用分类模型（每个类别各自的分数）
    let want = if p.meta.task == "multilabel" { "classify" } else { p.meta.task.as_str() };
    if m.task.as_deref().unwrap_or("detect") != want {
        return Err(msg(t!("模型的任务类型和项目不一致，不能导入")));
    }
    if m.classes.is_empty() || m.classes.iter().any(|c| c.trim().is_empty()) {
        return Err(msg(t!("请填写模型的类别名（和模型输出的顺序一致）")));
    }
    const KINDS: [&str; 7] = ["yolov8", "yolov5", "yolo_e2e", "yolox", "rtdetr", "detr", "wulabel"];
    if !KINDS.contains(&m.kind.as_str()) {
        return Err(msg(t!("不支持的模型格式：{kind}", kind = m.kind)));
    }
    let base = format!("外部_{}", chrono::Local::now().format("%Y%m%d_%H%M%S"));
    let mut name = base.clone();
    let mut i = 1;
    while p.root.join("runs").join(&name).exists() {
        name = format!("{base}_{i}");
        i += 1;
    }
    let dir = p.root.join("runs").join(&name);
    fs::create_dir_all(&dir)?;
    fs::copy(path, dir.join("model.onnx")).map_err(|e| msg(t!("复制模型失败：{e}", e = e)))?;
    write_info(p, &dir, m, path)?;
    let config = serde_json::json!({
        "model": "external", "displayName": m.name.trim(), "kind": m.kind, "classes": m.classes,
        "imgSize": m.img_size, "source": path,
    });
    let conn = p.conn.lock();
    conn.execute(
        "INSERT INTO runs (dir, engine, task, status, config_json, created_at) VALUES (?1, ?2, ?3, 'done', ?4, ?5)",
        params![name, EXTERNAL, p.meta.task, config.to_string(), db::now()],
    )?;
    Ok(conn.last_insert_rowid())
}

fn write_info(p: &Project, dir: &Path, m: &ExternalModel, source: &str) -> AppResult<()> {
    // 改类别时没传任务、关键点形状的，沿用原来记下的
    let old: serde_json::Value = fs::read_to_string(dir.join("model.json"))
        .ok()
        .and_then(|s| serde_json::from_str(&s).ok())
        .unwrap_or_default();
    let task = m.task.clone().or_else(|| old["task"].as_str().map(String::from)).unwrap_or_else(|| "detect".into());
    let kpt = m.kpt_shape.clone().map(|k| serde_json::json!(k)).unwrap_or_else(|| old["kptShape"].clone());
    let info = serde_json::json!({
        "kind": m.kind, "task": task,
        "classes": m.classes.iter().map(|c| c.trim()).collect::<Vec<_>>(),
        "imgSize": m.img_size, "use": m.use_classes, "source": source, "kptShape": kpt,
        "multiLabel": p.meta.task == "multilabel", "engine": EXTERNAL,
    });
    fs::write(dir.join("model.json"), serde_json::to_string_pretty(&info)?)?;
    Ok(())
}

/// 改外部模型的类别名 / 要用的类别
pub fn update_external(p: &Project, run_id: i64, m: &ExternalModel) -> AppResult<()> {
    let run = training::get_run(p, run_id)?;
    if run.engine != EXTERNAL {
        return Err(msg(t!("只有导入的外部模型可以改类别")));
    }
    let dir = PathBuf::from(&run.dir);
    write_info(p, &dir, m, run.config["source"].as_str().unwrap_or(""))?;
    let mut config = run.config.clone();
    config["classes"] = serde_json::json!(m.classes);
    config["displayName"] = serde_json::json!(m.name.trim());
    config["kind"] = serde_json::json!(m.kind);
    p.conn.lock().execute("UPDATE runs SET config_json = ?2 WHERE id = ?1", params![run_id, config.to_string()])?;
    Ok(())
}

// ---------- 数据增强预览 ----------

/// 一条标注的外接框 [x, y, w, h]（预览里画框用）
fn ann_box(kind: &str, data: &str) -> Option<[f64; 4]> {
    let v: serde_json::Value = serde_json::from_str(data).ok()?;
    match kind {
        "bbox" => {
            let a: Vec<f64> = serde_json::from_value(v).ok()?;
            (a.len() == 4).then(|| [a[0], a[1], a[2], a[3]])
        }
        "polygon" => {
            let a: Vec<f64> = serde_json::from_value(v).ok()?;
            if a.len() < 6 {
                return None;
            }
            let (x0, x1) = a.iter().step_by(2).fold((f64::MAX, f64::MIN), |(lo, hi), x| (lo.min(*x), hi.max(*x)));
            let (y0, y1) = a.iter().skip(1).step_by(2).fold((f64::MAX, f64::MIN), |(lo, hi), y| (lo.min(*y), hi.max(*y)));
            Some([x0, y0, x1 - x0, y1 - y0])
        }
        "keypoints" => crate::keypoints::parse(&v).map(|(b, _)| b),
        _ => None,
    }
}

/// 数据增强效果预览：随机挑几张已标注的图，每张按当前增强参数随机变两次，返回 JPEG（base64）
pub fn aug_preview(p: &Project, rt: &Runtime, aug: &serde_json::Value, img_size: u32, count: usize) -> AppResult<Vec<String>> {
    let items: Vec<serde_json::Value> = {
        let conn = p.conn.lock();
        let mut stmt = conn.prepare(
            "SELECT id, path FROM images WHERE status IN ('labeled', 'reviewed') ORDER BY RANDOM() LIMIT ?1",
        )?;
        let rows: Vec<(i64, String)> =
            stmt.query_map([count as i64], |r| Ok((r.get(0)?, r.get(1)?)))?.collect::<Result<_, _>>()?;
        let mut anns = conn.prepare("SELECT type, data_json FROM annotations WHERE image_id = ?1")?;
        let mut out = Vec::new();
        for (id, path) in rows {
            let boxes: Vec<[f64; 4]> = anns
                .query_map([id], |r| Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?)))?
                .flatten()
                .filter_map(|(k, d)| ann_box(&k, &d))
                .collect();
            out.push(serde_json::json!({ "path": p.resolve(&path), "boxes": boxes }));
        }
        out
    };
    if items.is_empty() {
        return Err(msg(t!("还没有已标注的图片，没法预览")));
    }
    let dir = p.root.join(".cache");
    fs::create_dir_all(&dir)?;
    let cfg_path = dir.join("augpreview.json");
    let cfg = serde_json::json!({ "task": p.meta.task, "img_size": img_size, "aug": aug, "n": 2, "images": items });
    fs::write(&cfg_path, serde_json::to_string(&cfg)?)?;
    let cfg_arg = cfg_path.to_string_lossy().to_string();
    let mut imgs = Vec::new();
    worker_events(rt, &["augpreview", cfg_arg.as_str()], &mut |v| {
        if v["type"] == "preview" {
            if let Some(s) = v["img"].as_str() {
                imgs.push(format!("data:image/jpeg;base64,{s}"));
            }
        }
    }, None)?;
    Ok(imgs)
}

// ---------- 打码 ----------

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Anonymize {
    /// 这些类别的标注区域打码（比如项目里标的「人脸」「车牌」）
    #[serde(default)]
    pub labels: Vec<i64>,
    /// 自动找人脸
    #[serde(default)]
    pub faces: bool,
    /// 自动找车牌
    #[serde(default)]
    pub plates: bool,
    /// mosaic 马赛克 / blur 模糊 / black 涂黑
    #[serde(default = "mosaic")]
    pub mode: String,
}

fn mosaic() -> String {
    "mosaic".into()
}

/// 给一批图片文件打码（直接改写文件，只能用在副本上）。files：(文件, 原项目里的图片 id)，标注区域从 src 项目读。返回打码的区域数
pub fn anonymize(
    src: &Project,
    rt: &Runtime,
    files: &[(PathBuf, i64)],
    a: &Anonymize,
    log: &(dyn Fn(String) + Sync),
    progress: &(dyn Fn(usize, usize) + Sync),
) -> AppResult<usize> {
    let mut auto = Vec::new();
    if a.faces {
        auto.push("face");
    }
    if a.plates {
        auto.push("license plate");
    }
    if a.labels.is_empty() && auto.is_empty() {
        return Ok(0);
    }
    let items: Vec<serde_json::Value> = {
        let conn = src.conn.lock();
        let mut stmt = conn.prepare("SELECT label_id, type, data_json FROM annotations WHERE image_id = ?1")?;
        let mut out = Vec::new();
        for (path, id) in files {
            let regions: Vec<[f64; 4]> = stmt
                .query_map([id], |r| Ok((r.get::<_, Option<i64>>(0)?, r.get::<_, String>(1)?, r.get::<_, String>(2)?)))?
                .flatten()
                .filter(|(l, _, _)| l.is_some_and(|l| a.labels.contains(&l)))
                .filter_map(|(_, k, d)| ann_box(&k, &d))
                .collect();
            // 没开自动查找时，没有要打码区域的图不用动
            if regions.is_empty() && auto.is_empty() {
                continue;
            }
            out.push(serde_json::json!({ "path": path, "regions": regions }));
        }
        out
    };
    if items.is_empty() {
        return Ok(0);
    }
    if !auto.is_empty() {
        crate::assist::ensure_deps(rt, log)?;
    }
    let cfg_path = std::env::temp_dir().join(format!("wulabel-anonymize-{}-{}.json", std::process::id(), db::now()));
    fs::write(&cfg_path, serde_json::to_string(&serde_json::json!({ "files": items, "auto": auto, "mode": a.mode }))?)?;
    let cfg_arg = cfg_path.to_string_lossy().to_string();
    let total = items.len();
    let mut regions = 0;
    log(t!("正在给 {total} 张图打码…", total = total));
    let r = worker_events(rt, &["anonymize", cfg_arg.as_str()], &mut |v| match v["type"].as_str() {
        Some("progress") => progress(v["done"].as_u64().unwrap_or(0) as usize, total),
        Some("log") => log(v["msg"].as_str().unwrap_or("").to_string()),
        Some("done") => regions = v["regions"].as_u64().unwrap_or(0) as usize,
        _ => {}
    }, None);
    let _ = fs::remove_file(&cfg_path);
    r?;
    Ok(regions)
}

// ---------- 重新评估 ----------

/// 用现在的数据（已标注、已审核的验证集 / 测试集）重新评估一个模型，结果覆盖这次训练的 eval.json。
/// progress(阶段, 完成, 总数)：阶段 export 导出数据、load 加载模型（总数 0）、val / test 评估验证集 / 测试集
pub fn evaluate_run(
    p: &Project,
    rt: &Runtime,
    run_id: i64,
    log: &(dyn Fn(String) + Sync),
    progress: &(dyn Fn(&str, usize, usize) + Sync),
) -> AppResult<f64> {
    let run = training::get_run(p, run_id)?;
    let weights = training::weights_of(p, run_id)?;
    let dir = PathBuf::from(&run.dir);
    let ds = dir.join("eval_dataset");
    let _ = fs::remove_dir_all(&ds);
    let format = if crate::project::is_classify(&p.meta.task) { Format::Cls } else { Format::Coco };
    log(t!("导出当前数据…"));
    // 训练时跳过的类别，重新评估时也跳过（模型里没有这些类别）
    let skip_classes: Vec<String> = run.config["skipClasses"]
        .as_array()
        .map(|a| a.iter().filter_map(|v| v.as_str().map(String::from)).collect())
        .unwrap_or_default();
    let opts = ExportOptions { batch: None, format, out_dir: ds.clone(), only_reviewed: false, ratios: [0.8, 0.2, 0.0], copy_files: false, skip_classes };
    let res = dataset::export(p, &opts, &|done, total| progress("export", done, total))?;
    progress("load", 0, 0);
    let cfg = serde_json::json!({ "dataset": ds, "out": dir, "weights": weights, "classes": res.classes });
    let cfg_path = dir.join("eval_config.json");
    fs::write(&cfg_path, serde_json::to_string_pretty(&cfg)?)?;
    let cfg_arg = cfg_path.to_string_lossy().to_string();
    let mut map50 = 0.0;
    let r = worker_events(rt, &["evaluate", cfg_arg.as_str()], &mut |v| match v["type"].as_str() {
        Some("log") => log(v["msg"].as_str().unwrap_or("").to_string()),
        Some("progress") => progress(
            v["split"].as_str().unwrap_or("val"),
            v["done"].as_u64().unwrap_or(0) as usize,
            v["total"].as_u64().unwrap_or(0) as usize,
        ),
        Some("done") => map50 = v["map50"].as_f64().unwrap_or(0.0),
        _ => {}
    }, None);
    let _ = fs::remove_dir_all(&ds);
    r?;
    // 外部模型没有训练过程的指标，用评估结果当「最好成绩」
    if run.engine == EXTERNAL {
        p.conn.lock().execute("UPDATE runs SET best_metric = ?2 WHERE id = ?1", params![run_id, map50])?;
    }
    Ok(map50)
}

// ---------- 误报测试 ----------

/// 正在进行的误报测试（同一时间一个），用来发停止命令
#[derive(Default)]
pub struct FpTest {
    stdin: Mutex<Option<ChildStdin>>,
}

impl FpTest {
    pub fn stop(&self) {
        if let Some(s) = self.stdin.lock().unwrap().as_mut() {
            let _ = writeln!(s, "{{\"cmd\":\"stop\"}}");
            let _ = s.flush();
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct FpConfig {
    pub run_id: i64,
    pub source: String,
    pub conf: f64,
    #[serde(default = "two")]
    pub fps: f64,
    #[serde(default)]
    pub max_seconds: f64,
    #[serde(default = "one")]
    pub consecutive: u32,
    #[serde(default = "ten")]
    pub cooldown: f64,
}

fn two() -> f64 {
    2.0
}
fn one() -> u32 {
    1
}
fn ten() -> f64 {
    10.0
}

/// 跑误报测试，事件（open / progress / alarm）交给 sink，返回最后的统计。误报帧存在项目 .cache/fptest/<时间>/
pub fn fp_test(
    p: &Project,
    rt: &Runtime,
    job: &FpTest,
    cfg: &FpConfig,
    sink: &(dyn Fn(&serde_json::Value) + Sync),
) -> AppResult<serde_json::Value> {
    let source = cfg.source.trim();
    if source.is_empty() {
        return Err(msg(t!("请选择视频文件或填写视频流地址")));
    }
    if !source.contains("://") && !Path::new(source).is_file() {
        return Err(msg(t!("视频文件不存在")));
    }
    let weights = training::weights_of(p, cfg.run_id)?;
    let out = p.root.join(".cache").join("fptest").join(chrono::Local::now().format("%Y%m%d_%H%M%S").to_string());
    fs::create_dir_all(&out)?;
    let wcfg = serde_json::json!({
        "source": source, "weights": weights, "conf": cfg.conf, "fps": cfg.fps, "max_seconds": cfg.max_seconds,
        "consecutive": cfg.consecutive, "cooldown": cfg.cooldown, "out": out,
    });
    let cfg_path = out.join("config.json");
    fs::write(&cfg_path, serde_json::to_string(&wcfg)?)?;
    let cfg_arg = cfg_path.to_string_lossy().to_string();
    let mut summary = None;
    let set_stdin = |s: Option<ChildStdin>| *job.stdin.lock().unwrap() = s;
    let r = worker_events(rt, &["fptest", cfg_arg.as_str()], &mut |v| {
        if v["type"] == "done" {
            summary = Some(v.clone());
        } else {
            sink(v);
        }
    }, Some(&set_stdin));
    // 配置里有原始的视频流地址（可能带密码），用完就删，不留在项目文件夹里
    let _ = fs::remove_file(&cfg_path);
    r?;
    let mut s = summary.ok_or_else(|| msg(t!("误报测试没有返回结果")))?;
    s["dir"] = serde_json::json!(out.to_string_lossy());
    // 记到训练记录里，交付报告会用到最近一次的结果
    let mut rec = s.clone();
    // 视频流地址里可能有账号密码，报告里只放脱敏后的地址
    let shown = if source.contains("://") {
        crate::video::mask_url(source)
    } else {
        Path::new(source).file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default()
    };
    rec["source"] = serde_json::json!(shown);
    rec["conf"] = serde_json::json!(cfg.conf);
    rec["at"] = serde_json::json!(db::now());
    if let Ok(run) = training::get_run(p, cfg.run_id) {
        let _ = fs::write(PathBuf::from(run.dir).join("fptest.json"), serde_json::to_string(&rec)?);
    }
    Ok(s)
}

/// 把误报帧加进数据集当负样本：导入后直接标成「已审核」（没有标注 = 这张图里没有目标），训练时模型会学着不报
pub fn import_negatives(p: &Project, paths: &[String]) -> AppResult<usize> {
    let files: Vec<PathBuf> = paths.iter().map(PathBuf::from).filter(|f| f.is_file()).collect();
    if files.is_empty() {
        return Err(msg(t!("没有可加入的图片")));
    }
    let (_, ids) = crate::images::import_mapped(p, &files, true, &|_, _| {})?;
    let conn = p.conn.lock();
    let mut n = 0;
    for id in ids.values() {
        // 已经有标注的图（重复导入）不改
        n += conn.execute(
            "UPDATE images SET status = 'reviewed'
             WHERE id = ?1 AND status = 'todo' AND NOT EXISTS (SELECT 1 FROM annotations a WHERE a.image_id = images.id)",
            [id],
        )?;
    }
    Ok(n)
}
