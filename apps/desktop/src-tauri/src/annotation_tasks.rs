//! Runtime and dataset interchange for pixel masks and OCR text regions.

use std::collections::HashMap;
use std::fs;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};

use image::ImageDecoder;
use rusqlite::{params, OptionalExtension};
use serde::{Deserialize, Serialize};

use crate::annotations::{self, Annotation};
use crate::dataset::{self, ExportOptions, ExportResult, Format};
use crate::error::{msg, AppResult};
use crate::project::Project;
use crate::runtime::Runtime;
use crate::{evaltools, t, training};

pub fn is_special(task: &str) -> bool {
    matches!(task, "semantic" | "ocr")
}

#[derive(Clone, Copy, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum OcrDetector {
    Whole,
    Db,
    YoloDetect,
    YoloSegment,
}

#[derive(Clone, Deserialize, Serialize)]
#[serde(default)]
pub struct Model {
    pub model: String,
    pub detector: String,
    pub detector_type: Option<OcrDetector>,
    pub detector_confidence: f64,
    pub dictionary: String,
    pub classes: Vec<String>,
    pub normalization: String,
    pub size: u32,
    pub height: u32,
}

impl Default for Model {
    fn default() -> Self {
        Self {
            model: String::new(),
            detector: String::new(),
            detector_type: None,
            detector_confidence: 0.25,
            dictionary: String::new(),
            classes: vec![],
            normalization: "imagenet".into(),
            size: 512,
            height: 48,
        }
    }
}

#[derive(Clone, Deserialize, Serialize)]
pub struct TextRegion {
    pub points: [[f64; 2]; 4],
    pub transcription: String,
    #[serde(default)]
    pub difficult: bool,
}

// Mask runs are row-major [project label ID, length] pairs. ID zero is background.
pub type Mask = Vec<[u64; 2]>;

pub fn mask(data: &serde_json::Value, w: u32, h: u32) -> AppResult<Mask> {
    let runs: Mask = serde_json::from_value(data.clone())?;
    let dimensions = u64::from(w) * u64::from(h);
    let len = runs.iter().try_fold(0u64, |total, &[label, count]| {
        if count == 0 || label > i64::MAX as u64 { return None; }
        total.checked_add(count)
    });
    if len != Some(dimensions) || dimensions == 0 {
        return Err(msg(t!("掩膜尺寸与图片不匹配")));
    }
    Ok(runs)
}

pub fn text_region(data: &serde_json::Value, w: u32, h: u32) -> AppResult<TextRegion> {
    let region: TextRegion = serde_json::from_value(data.clone())?;
    if region.points.iter().any(|[x, y]| {
        !x.is_finite() || !y.is_finite() || *x < 0.0 || *y < 0.0 || *x > f64::from(w) || *y > f64::from(h)
    }) {
        return Err(msg(t!("文字框超出了图片范围")));
    }
    Ok(region)
}

fn check_task(p: &Project) -> AppResult<()> {
    if is_special(&p.meta.task) { Ok(()) } else { Err(msg(t!("项目任务与模型不匹配"))) }
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
pub struct OcrReviewItem {
    id: i64,
    name: String,
    status: String,
    text: String,
    regions: usize,
    difficult: bool,
}

pub fn ocr_review_items(p: &Project, batch: Option<i64>) -> AppResult<Vec<OcrReviewItem>> {
    if p.meta.task != "ocr" {
        return Err(msg(t!("项目任务与标注不匹配")));
    }
    let conn = p.conn.lock();
    let mut stmt = conn.prepare(
        "SELECT i.id, i.path, i.status,
                COALESCE(CASE WHEN json_valid(a.data_json) THEN substr(json_extract(a.data_json, '$.transcription'), 1, 90) END, ''),
                COALESCE(s.regions, 0), COALESCE(s.difficult, 0)
         FROM images i
         LEFT JOIN (
             SELECT image_id, MIN(id) AS first, COUNT(*) AS regions,
                    MAX(CASE WHEN json_valid(data_json) THEN json_extract(data_json, '$.difficult') = 1 ELSE 0 END) AS difficult
             FROM annotations WHERE type = 'ocr' GROUP BY image_id
         ) s ON s.image_id = i.id
         LEFT JOIN annotations a ON a.id = s.first
         WHERE (?1 IS NULL OR i.batch = ?1) ORDER BY i.id",
    )?;
    let rows = stmt.query_map([batch], |row| {
        let path: String = row.get(1)?;
        let name = Path::new(&path).file_name().map(|name| name.to_string_lossy().into_owned()).unwrap_or(path);
        Ok(OcrReviewItem {
            id: row.get(0)?, name, status: row.get(2)?, text: row.get(3)?,
            regions: row.get(4)?, difficult: row.get(5)?,
        })
    })?;
    Ok(rows.collect::<Result<_, _>>()?)
}

pub fn model(p: &Project) -> AppResult<Option<Model>> {
    check_task(p)?;
    match fs::read(p.root.join("annotation-model.json")) {
        Ok(data) => Ok(Some(serde_json::from_slice(&data)?)),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(e.into()),
    }
}

fn check_model(task: &str, m: &Model) -> AppResult<()> {
    let is_onnx = |s: &str| {
        let path = Path::new(s);
        path.is_file() && path.extension().is_some_and(|ext| ext.eq_ignore_ascii_case("onnx"))
    };
    if !is_onnx(&m.model) {
        return Err(msg(t!("请选择有效的 ONNX 模型文件")));
    }
    if !(32..=4096).contains(&m.size) || !(8..=256).contains(&m.height) {
        return Err(msg(t!("模型输入尺寸无效")));
    }
    if task == "semantic" {
        let unique = m.classes.iter().collect::<std::collections::HashSet<_>>();
        if m.classes.is_empty() || m.classes.len() > 255 || unique.len() != m.classes.len()
            || m.classes.iter().any(|name| name.trim().is_empty() || name.trim() != name)
            || !matches!(m.normalization.as_str(), "imagenet" | "unit")
        {
            return Err(msg(t!("请按模型顺序填写互不重复的前景类别（最多 255 类）")));
        }
    } else {
        let detector = m.detector_type.unwrap_or(if m.detector.is_empty() { OcrDetector::Whole } else { OcrDetector::Db });
        if !matches!(detector, OcrDetector::Whole) && !is_onnx(&m.detector) {
            return Err(msg(t!("请选择有效的定位 ONNX 模型文件")));
        }
        if matches!(detector, OcrDetector::YoloDetect | OcrDetector::YoloSegment)
            && !(0.01..=1.0).contains(&m.detector_confidence)
        {
            return Err(msg(t!("YOLO 定位置信度须在 0.01 到 1 之间")));
        }
        if !Path::new(&m.dictionary).is_file() {
            return Err(msg(t!("请选择 OCR 字符字典")));
        }
    }
    Ok(())
}

pub fn save_model(p: &Project, m: &Model) -> AppResult<()> {
    check_task(p)?;
    check_model(&p.meta.task, m)?;
    fs::write(p.root.join("annotation-model.json"), serde_json::to_vec_pretty(m)?)?;
    Ok(())
}

fn image_path(p: &Project, id: i64) -> AppResult<PathBuf> {
    let path: Option<String> = p.conn.lock().query_row(
        "SELECT path FROM images WHERE id = ?1", [id], |r| r.get(0),
    ).optional()?;
    Ok(p.resolve(&path.ok_or_else(|| msg(t!("图片不存在")))?))
}

fn encode_mask(values: impl Iterator<Item = u64>) -> Mask {
    let mut runs: Mask = Vec::new();
    for value in values {
        match runs.last_mut() {
            Some([last, count]) if *last == value => *count += 1,
            _ => runs.push([value, 1]),
        }
    }
    runs
}

pub fn import_mask(p: &Project, id: i64, path: &Path) -> AppResult<Annotation> {
    if p.meta.task != "semantic" {
        return Err(msg(t!("只有语义分割项目支持导入掩膜")));
    }
    let image = annotations::load(p, id)?;
    let raster = image::ImageReader::with_format(std::io::BufReader::new(fs::File::open(path)?), image::ImageFormat::Png).decode()?;
    let raster = raster.as_luma8().ok_or_else(|| msg(t!("请选择 8 位灰度类别索引 PNG")))?;
    if raster.dimensions() != (image.width, image.height) {
        return Err(msg(t!("掩膜尺寸与图片不匹配")));
    }
    let labels = annotations::list_labels(p)?;
    let ids = [0].into_iter().chain(labels.iter().map(|label| label.id as u64)).collect::<Vec<_>>();
    if raster.as_raw().iter().any(|&v| usize::from(v) >= ids.len()) {
        return Err(msg(t!("掩膜含有未定义的类别索引，请先添加对应类别")));
    }
    let runs = encode_mask(raster.as_raw().iter().map(|&v| ids[usize::from(v)]));
    Ok(Annotation { kind: "mask".into(), label_id: None, data: serde_json::to_value(runs)?, score: None, source: "manual".into() })
}

#[derive(Serialize)]
pub struct Prediction {
    pub images: usize,
    pub failed: usize,
    pub first_error: Option<String>,
}

pub fn predict(
    p: &Project, rt: &Runtime, id: Option<i64>, batch: Option<i64>, progress: &dyn Fn(usize, usize),
) -> AppResult<Prediction> {
    check_task(p)?;
    let config = model(p)?.ok_or_else(|| msg(t!("请先配置 ONNX 模型")))?;
    check_model(&p.meta.task, &config)?;
    let targets = if let Some(id) = id {
        if let Some(batch) = batch {
            let belongs: bool = p.conn.lock().query_row(
                "SELECT EXISTS (SELECT 1 FROM images WHERE id = ?1 AND batch = ?2)",
                params![id, batch], |row| row.get(0),
            )?;
            if !belongs {
                return Err(msg(t!("图片不在当前子项目中")));
            }
        }
        let current = annotations::load(p, id)?;
        if current.status != "todo" || !current.annotations.is_empty() {
            return Err(msg(t!("预标注只处理没有标注的未确认图片")));
        }
        vec![(id, image_path(p, id)?)]
    } else {
        training::prelabel_targets(p, batch)?
    };
    let mut result = Prediction { images: 0, failed: 0, first_error: None };
    if targets.is_empty() { return Ok(result); }
    let class_ids = if p.meta.task == "semantic" {
        training::class_map(p, &config.classes)?
    } else {
        vec![]
    };
    let path = annotation_request_path(p)?;
    let input = serde_json::json!({
        "task": p.meta.task, "model": config,
        "images": targets.iter().map(|(id, path)| serde_json::json!({"id": id, "path": path})).collect::<Vec<_>>(),
    });
    fs::write(&path, serde_json::to_vec(&input)?)?;
    let mut done = 0;
    progress(done, targets.len());
    let report = evaltools::worker_events(rt, &["annotation-infer", &path.to_string_lossy()], &mut |event| {
        let parsed = match event["type"].as_str() {
            Some("annotations") => (|| -> AppResult<bool> {
                let id = event["id"].as_i64().ok_or_else(|| msg(t!("图片不存在")))?;
                let image = annotations::load(p, id)?;
                let mut anns: Vec<Annotation> = serde_json::from_value(event["annotations"].clone())?;
                for a in &mut anns {
                    a.source = "model".into();
                    if a.kind == "mask" && p.meta.task == "semantic" {
                        let mut runs = mask(&a.data, image.width, image.height)?;
                        for [class, _] in &mut runs {
                            if *class > 0 {
                                *class = *class_ids.get(*class as usize - 1)
                                    .ok_or_else(|| msg(t!("模型输出了未知的类别索引")))? as u64;
                            }
                        }
                        a.data = serde_json::to_value(runs)?;
                    } else if a.kind == "ocr" && p.meta.task == "ocr" {
                        text_region(&a.data, image.width, image.height)?;
                    } else {
                        return Err(msg(t!("项目任务与模型不匹配")));
                    }
                }
                if image.status != "todo" || !image.annotations.is_empty() || anns.is_empty() {
                    return Ok(false);
                }
                annotations::save_predictions(p, id, &anns)
            })(),
            Some("image-error") => Err(msg(event["msg"].as_str().unwrap_or("ONNX inference failed"))),
            _ => return,
        };
        match parsed {
            Ok(true) => result.images += 1,
            Ok(false) => {},
            Err(error) => {
                result.failed += 1;
                result.first_error.get_or_insert_with(|| error.to_string());
            }
        }
        done += 1;
        progress(done, targets.len());
    }, None);
    let _ = fs::remove_file(path);
    report?;
    Ok(result)
}

fn annotation_request_path(p: &Project) -> AppResult<PathBuf> {
    let cache = p.root.join(".cache");
    fs::create_dir_all(&cache)?;
    let mut nonce = [0u8; 12];
    getrandom::getrandom(&mut nonce).map_err(|e| msg(e.to_string()))?;
    let filename = nonce.iter().map(|byte| format!("{byte:02x}")).collect::<String>();
    Ok(cache.join(format!("annotation-{filename}.json")))
}

fn region_crop(p: &Project, id: i64, points: [[f64; 2]; 4]) -> AppResult<(TextCrop, image::RgbImage)> {
    if p.meta.task != "ocr" {
        return Err(msg(t!("项目任务与标注不匹配")));
    }
    let source = crate::images::decode(&image_path(p, id)?)?.into_rgb8();
    let crop = TextCrop::for_image(points, source.width(), source.height())
        .ok_or_else(|| msg(t!("四点框无效，请检查顶点顺序和大小")))?;
    Ok((crop, source))
}

pub fn crop_preview(p: &Project, id: i64, points: [[f64; 2]; 4]) -> AppResult<Vec<u8>> {
    let (crop, source) = region_crop(p, id, points)?;
    let scale = (960. / f64::from(crop.width.max(crop.height))).min(1.);
    let width = (f64::from(crop.width) * scale).round() as u32;
    let height = (f64::from(crop.height) * scale).round() as u32;
    let preview = image::DynamicImage::ImageRgb8(crop.render(&source, width.max(2), height.max(2)));
    let mut bytes = std::io::Cursor::new(Vec::new());
    preview.write_to(&mut bytes, image::ImageFormat::Png)?;
    Ok(bytes.into_inner())
}

pub fn recognize_crop(p: &Project, rt: &Runtime, id: i64, points: [[f64; 2]; 4]) -> AppResult<String> {
    let (crop, source) = region_crop(p, id, points)?;
    let mut config = model(p)?.ok_or_else(|| msg(t!("请先配置 ONNX 模型")))?;
    config.detector_type = Some(OcrDetector::Whole);
    config.detector.clear();
    check_model("ocr", &config)?;
    let path = annotation_request_path(p)?;
    let png = path.with_extension("png");
    let result = (|| {
        crop.apply(&source).save(&png)?;
        let request = serde_json::json!({ "task": "ocr-recognize-crop", "model": config, "crop": png });
        fs::write(&path, serde_json::to_vec(&request)?)?;
        let mut text = None;
        evaltools::worker_events(rt, &["annotation-infer", &path.to_string_lossy()], &mut |event| {
            if event["type"] == "ocr-text" {
                text = event["text"].as_str().map(String::from);
            }
        }, None)?;
        text.ok_or_else(|| msg(t!("识别模型未返回结果")))
    })();
    let _ = fs::remove_file(path);
    let _ = fs::remove_file(png);
    result
}

pub fn import_ocr(p: &Project, dir: &Path, progress: &(dyn Fn(usize, usize) + Sync)) -> AppResult<crate::dataset_import::DatasetImportResult> {
    let root = dir.canonicalize()?;
    let labels = [("unset", root.join("Label.txt")), ("train", root.join("train/Label.txt")),
        ("val", root.join("val/Label.txt")), ("test", root.join("test/Label.txt"))];
    let mut items = Vec::new();
    for (split, label_path) in labels {
        if !label_path.is_file() { continue; }
        let text = fs::read_to_string(label_path)?;
        for line in text.trim_start_matches('\u{feff}').lines().filter(|line| !line.trim().is_empty()) {
            let (name, data) = line.split_once('\t').ok_or_else(|| msg(t!("OCR Label.txt 行格式无效")))?;
            let name = name.replace('\\', "/");
            let relative = Path::new(&name);
            if relative.components().any(|c| !matches!(c, std::path::Component::Normal(_))) {
                return Err(msg(t!("OCR 图片路径必须位于数据集目录内")));
            }
            let mut path = root.join(relative);
            // MidoOCR's labels reference the image folder by its name.
            if !path.is_file() && relative.parent().and_then(Path::file_name) == root.file_name() {
                if let Some(file) = relative.file_name() {
                    path = root.join(file);
                }
            }
            let path = path.canonicalize()?;
            if !path.starts_with(&root) || !crate::images::is_image(&path) {
                return Err(msg(t!("OCR 图片路径必须位于数据集目录内")));
            }
            let regions: Vec<TextRegion> = serde_json::from_str(data)?;
            items.push((path, split, regions));
        }
    }
    if items.is_empty() { return Err(msg(t!("未找到包含图片记录的 OCR Label.txt"))); }
    let sources = items.iter().map(|(path, _, _)| path.clone()).collect::<Vec<_>>();
    let (imported, mapping) = crate::images::import_mapped(p, &sources, true, progress)?;
    let mut result = crate::dataset_import::DatasetImportResult {
        batch: imported.batch,
        format: "PaddleOCR".into(), images: items.len(), added: imported.added, duplicated: imported.duplicated,
        boxes: 0, labels_added: vec![], kept_existing: 0, failed: imported.failed,
    };
    for (path, split, regions) in items {
        let Some(&id) = mapping.get(&path) else { continue };
        let existing = annotations::load(p, id)?;
        if !existing.annotations.is_empty() || existing.status != "todo" {
            result.kept_existing += 1;
            continue;
        }
        let anns = regions.into_iter().map(|region| {
            Ok(Annotation { kind: "ocr".into(), data: serde_json::to_value(region)?, label_id: None, score: None, source: "manual".into() })
        }).collect::<AppResult<Vec<_>>>()?;
        if let Err(error) = annotations::save(p, id, &anns) {
            result.failed.push(format!("{}: {error}", path.display()));
            continue;
        }
        annotations::set_status(p, id, "labeled")?;
        if split != "unset" {
            dataset::set_split(p, &[id], split)?;
        }
        result.boxes += anns.len();
    }
    Ok(result)
}

// Map the output rectangle into the four annotated corners in their recorded order.
struct TextCrop {
    width: u32,
    height: u32,
    x: [f64; 3],
    y: [f64; 3],
    warp: [f64; 2],
}

impl TextCrop {
    fn for_image(points: [[f64; 2]; 4], width: u32, height: u32) -> Option<Self> {
        if points.iter().any(|[x, y]| {
            !x.is_finite() || !y.is_finite() || *x < 0. || *y < 0. || *x > f64::from(width) || *y > f64::from(height)
        }) {
            return None;
        }
        let max_x = f64::from(width.saturating_sub(1));
        let max_y = f64::from(height.saturating_sub(1));
        Self::new(points.map(|[x, y]| [x.min(max_x), y.min(max_y)]))
    }

    fn new(points: [[f64; 2]; 4]) -> Option<Self> {
        let edge = |i: usize| {
            let a = points[i % 4];
            let b = points[(i + 1) % 4];
            [b[0] - a[0], b[1] - a[1]]
        };
        let turn = |i| {
            let [x, y] = edge(i);
            let [u, v] = edge(i + 1);
            x * v - y * u
        };
        if !(0..4).all(|i| turn(i).abs() > 1e-6 && turn(i).signum() == turn(0).signum()) {
            return None;
        }
        let length = |i| { let [x, y] = edge(i); x.hypot(y) };
        let [[x0, y0], [x1, y1], [x2, y2], [x3, y3]] = points;
        let (dx1, dx2, dy1, dy2) = (x1 - x2, x3 - x2, y1 - y2, y3 - y2);
        let (sx, sy) = (x0 - x1 + x2 - x3, y0 - y1 + y2 - y3);
        let det = dx1 * dy2 - dx2 * dy1;
        let g = (sx * dy2 - dx2 * sy) / det;
        let h = (dx1 * sy - sx * dy1) / det;
        if ![1. + g, 1. + h, 1. + g + h].iter().all(|value| value.is_finite() && *value > 1e-9) {
            return None;
        }
        Some(Self {
            // The editor stores pixel coordinates, so the first and last pixels both count.
            width: (length(0).max(length(2)).round() as u32).saturating_add(1).max(2),
            height: (length(1).max(length(3)).round() as u32).saturating_add(1).max(2),
            x: [x1 - x0 + g * x1, x3 - x0 + h * x3, x0],
            y: [y1 - y0 + g * y1, y3 - y0 + h * y3, y0],
            warp: [g, h],
        })
    }

    fn apply(&self, source: &image::RgbImage) -> image::RgbImage {
        self.render(source, self.width, self.height)
    }

    fn render(&self, source: &image::RgbImage, width: u32, height: u32) -> image::RgbImage {
        let (max_x, max_y) = ((source.width() - 1) as f64, (source.height() - 1) as f64);
        image::RgbImage::from_fn(width, height, |x, y| {
            let u = f64::from(x) / f64::from(width - 1);
            let v = f64::from(y) / f64::from(height - 1);
            let scale = self.warp[0] * u + self.warp[1] * v + 1.;
            let at = |[a, b, c]: [f64; 3], max| ((a * u + b * v + c) / scale).clamp(0., max) as f32;
            image::imageops::interpolate_bilinear(source, at(self.x, max_x), at(self.y, max_y))
                .expect("coordinates are clamped to the source image")
        })
    }
}

fn export_recognition(
    p: &Project, out: &Path, rows: Vec<(i64, String, String, String)>, progress: &dyn Fn(usize, usize),
) -> AppResult<ExportResult> {
    let mut inputs = Vec::new();
    let mut name_counts = HashMap::new();
    for (id, path, split, hash) in rows {
        let image = annotations::load(p, id)?;
        let split = match split.as_str() { "val" => "val", "test" => "test", _ => "train" };
        let stem = Path::new(&image.name).file_stem().and_then(|name| name.to_str()).unwrap_or(&image.name);
        let regions = image.annotations.iter().filter(|a| a.kind == "ocr");
        let multiple = regions.clone().count() > 1;
        let mut crops = Vec::new();
        for (index, a) in regions.enumerate() {
            let region = text_region(&a.data, image.width, image.height)?;
            if region.transcription.trim().is_empty() {
                continue;
            }
            if region.transcription.contains(['\t', '\r', '\n']) {
                return Err(msg(t!("图片「{name}」的第 {n} 个文字框含制表符或换行，无法写入识别清单",
                    name = image.name, n = index + 1)));
            }
            let crop = TextCrop::for_image(region.points, image.width, image.height).ok_or_else(|| msg(t!(
                "图片「{name}」的第 {n} 个四点框无效，请检查顶点顺序和大小", name = image.name, n = index + 1
            )))?;
            if stem.contains(['\t', '\r', '\n']) {
                return Err(msg(t!("图片「{name}」的文件名含制表符或换行，无法写入识别清单", name = image.name)));
            }
            let name = if multiple { format!("{stem}__box_{}", index + 1) } else { stem.to_owned() };
            *name_counts.entry((split, name.to_lowercase())).or_insert(0usize) += 1;
            crops.push((name, crop, region.transcription));
        }
        if !crops.is_empty() {
            inputs.push((id, p.resolve(&path), split, hash, crops));
        }
    }
    if inputs.is_empty() {
        return Err(msg(t!("没有可导出的 OCR 文字，请先确认至少一个有文字的框")));
    }

    dataset::prepare_out(out)?;
    let mut manifests = HashMap::new();
    for split in ["train", "val", "test"] {
        if split != "test" || inputs.iter().any(|(_, _, group, _, _)| *group == split) {
            fs::create_dir_all(out.join(split))?;
            manifests.insert(split, BufWriter::new(fs::File::create(out.join(format!("{split}.txt")))?));
        }
    }
    let mut result = ExportResult {
        out_dir: out.to_string_lossy().into_owned(), images: 0, boxes: 0, polys: 0, tags: 0,
        kpts: 0, train: 0, val: 0, test: 0, classes: vec![], files: vec![],
    };
    progress(0, inputs.len());
    for (i, (id, path, split, hash, crops)) in inputs.iter().enumerate() {
        let source = crate::images::decode(path)?.into_rgb8();
        let count = crops.len();
        let manifest = manifests.get_mut(split).unwrap();
        for (stem, crop, text) in crops {
            let name = if name_counts[&(*split, stem.to_lowercase())] > 1 {
                // Use image identity, so changing export order never changes which suffix a crop gets.
                let suffix = blake3::hash(hash.as_bytes()).to_hex();
                format!("{stem}__{}.jpg", &suffix[..16])
            } else {
                format!("{stem}.jpg")
            };
            let relative = format!("{split}/{name}");
            let target = out.join(&relative);
            let file = fs::File::create_new(&target).map_err(|e| msg(t!("无法创建 OCR 裁剪图「{path}」：{e}", path = target.display(), e = e)))?;
            let mut writer = BufWriter::new(file);
            image::codecs::jpeg::JpegEncoder::new(&mut writer).encode_image(&crop.apply(&source))?;
            writer.flush()?;
            writeln!(manifest, "{relative}\t{text}")?;
            result.files.push((target, *id));
            result.images += 1;
        }
        match *split {
            "val" => result.val += count,
            "test" => result.test += count,
            _ => result.train += count,
        }
        progress(i + 1, inputs.len());
    }
    for mut manifest in manifests.into_values() {
        manifest.flush()?;
    }
    result.boxes = result.images;
    Ok(result)
}

pub fn export(p: &Project, opts: &ExportOptions, progress: &dyn Fn(usize, usize)) -> AppResult<ExportResult> {
    let semantic = p.meta.task == "semantic";
    if !(semantic && opts.format == Format::Mask || p.meta.task == "ocr" && matches!(opts.format, Format::Ocr | Format::OcrRecognition)) {
        return Err(msg(t!("导出格式与项目任务不匹配")));
    }
    dataset::assign_splits(p, opts.ratios, false, opts.batch)?;
    let labels = if semantic { annotations::list_labels(p)? } else { vec![] };
    if labels.len() > 255 {
        return Err(msg(t!("8 位掩膜最多支持 255 个前景类别")));
    }
    let ids = labels.iter().enumerate().map(|(i, label)| (label.id as u64, (i + 1) as u8)).collect::<HashMap<_, _>>();
    let classes = labels.into_iter().map(|label| label.name).collect::<Vec<_>>();
    let rows = {
        let conn = p.conn.lock();
        let status = if opts.only_reviewed { "status = 'reviewed'" } else { "status IN ('labeled', 'reviewed')" };
        let mut stmt = conn.prepare(&format!("SELECT id, path, split, hash FROM images WHERE {status} AND (?1 IS NULL OR batch = ?1) ORDER BY id"))?;
        let rows = stmt.query_map([opts.batch], |row| Ok((row.get::<_, i64>(0)?, row.get::<_, String>(1)?, row.get::<_, String>(2)?, row.get::<_, String>(3)?)))?;
        rows.collect::<Result<Vec<_>, _>>()?
    };
    if rows.is_empty() { return Err(msg(t!("没有已标注的图片"))); }
    let out = &opts.out_dir;
    if opts.format == Format::OcrRecognition {
        return export_recognition(p, out, rows, progress);
    }
    dataset::prepare_out(out)?;
    let mut result = ExportResult {
        out_dir: out.to_string_lossy().into_owned(), images: rows.len(), boxes: 0, polys: 0, tags: 0,
        kpts: 0, train: 0, val: 0, test: 0, classes, files: vec![],
    };
    let mut ocr_lines: HashMap<&str, String> = HashMap::new();
    progress(0, rows.len());
    for (i, (id, path, split, _)) in rows.iter().enumerate() {
        let split = match split.as_str() {
            "val" => { result.val += 1; "val" }
            "test" => { result.test += 1; "test" }
            _ => { result.train += 1; "train" }
        };
        let image = annotations::load(p, *id)?;
        let src = p.resolve(path);
        let mut decoder = image::ImageReader::open(&src)?.with_guessed_format()?.into_decoder()?;
        let normalize = decoder.orientation()? != image::metadata::Orientation::NoTransforms;
        drop(decoder);
        let extension = if normalize { "png" } else { src.extension().and_then(|ext| ext.to_str()).unwrap_or("jpg") };
        let filename = format!("{id}.{extension}");
        let relative = format!("images/{split}/{filename}");
        let destination = out.join(&relative);
        fs::create_dir_all(destination.parent().unwrap())?;
        if normalize {
            crate::images::decode(&src)?.save(&destination)?;
        } else {
            fs::copy(src, &destination)?;
        }
        result.files.push((destination, *id));
        if semantic {
            let mut pixels = vec![0; image.width as usize * image.height as usize];
            if let Some(a) = image.annotations.iter().find(|a| a.kind == "mask") {
                let mut offset = 0;
                for [label, count] in mask(&a.data, image.width, image.height)? {
                    let end = offset + count as usize;
                    let value = if label == 0 { 0 } else { *ids.get(&label).ok_or_else(|| msg(t!("掩膜含有已删除的类别")))? };
                    pixels[offset..end].fill(value);
                    offset = end;
                }
            }
            let dir = out.join("masks").join(split);
            fs::create_dir_all(&dir)?;
            image::save_buffer(dir.join(format!("{id}.png")), &pixels, image.width, image.height, image::ColorType::L8)?;
        } else {
            let regions = image.annotations.iter().filter(|a| a.kind == "ocr")
                .map(|a| text_region(&a.data, image.width, image.height)).collect::<AppResult<Vec<_>>>()?;
            result.boxes += regions.len();
            let line = format!("{relative}\t{}\n", serde_json::to_string(&regions)?);
            ocr_lines.entry(split).or_default().push_str(&line);
        }
        progress(i + 1, rows.len());
    }
    if semantic {
        let classes = std::iter::once("background").chain(result.classes.iter().map(String::as_str)).collect::<Vec<_>>();
        fs::write(out.join("classes.json"), serde_json::to_vec_pretty(&classes)?)?;
    } else {
        for (split, lines) in ocr_lines {
            let dir = out.join(split);
            fs::create_dir_all(&dir)?;
            fs::write(dir.join("Label.txt"), lines)?;
        }
    }
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{dataset::tests::temp, images};
    use image::{ImageBuffer, Luma, Rgb, RgbImage};

    fn fixture(task: &str, name: &str) -> (PathBuf, Project) {
        let base = temp(name);
        let source = base.join("source");
        fs::create_dir(&source).unwrap();
        for i in 1..=3 {
            RgbImage::from_pixel(8, 8, Rgb([i, 2, 3])).save(source.join(format!("{i}.png"))).unwrap();
        }
        let project = Project::create(&base, "project", task).unwrap();
        images::import(&project, &images::collect(&[source]), true, &|_, _| {}).unwrap();
        (base, project)
    }

    fn options(base: &Path, format: Format, name: &str) -> ExportOptions {
        ExportOptions {
            batch: None,
            format, out_dir: base.join(name), only_reviewed: false, ratios: [0.8, 0.2, 0.0],
            copy_files: true, skip_classes: vec![],
        }
    }

    #[test]
    fn semantic_export_round_trips_class_ids_and_uses_stable_splits() {
        let (base, project) = fixture("semantic", "semantic-mask-export");
        let unused = annotations::add_label(&project, "unused", "#ff0000").unwrap();
        let road = annotations::add_label(&project, "road", "#00ff00").unwrap();
        annotations::delete_label(&project, unused.id).unwrap();
        let raster = ImageBuffer::from_fn(8, 8, |x, _| Luma([if x < 4 { 1u8 } else { 0 }]));
        let path = base.join("mask.png");
        raster.save(&path).unwrap();
        for id in 1..=3 {
            let annotation = import_mask(&project, id, &path).unwrap();
            assert_eq!(annotation.data[0], serde_json::json!([road.id, 4]));
            annotations::save(&project, id, &[annotation]).unwrap();
        }
        let result = dataset::export(&project, &options(&base, Format::Mask, "first"), &|_, _| {}).unwrap();
        let repeat = dataset::export(&project, &options(&base, Format::Mask, "second"), &|_, _| {}).unwrap();
        assert_eq!((result.train, result.val, result.test), (2, 1, 0));
        for ((a, a_id), (b, b_id)) in result.files.iter().zip(&repeat.files) {
            assert_eq!(a_id, b_id);
            assert_eq!(a.strip_prefix(base.join("first")).unwrap(), b.strip_prefix(base.join("second")).unwrap());
            let split = a.parent().unwrap().file_name().unwrap();
            let path = base.join("first/masks").join(split).join(format!("{a_id}.png"));
            assert_eq!(image::open(path).unwrap().to_luma8(), raster);
        }
        drop(project);
        fs::remove_dir_all(base).unwrap();
    }

    #[test]
    fn paddle_labels_keep_text_quad_difficult_flag_and_split() {
        let (base, project) = fixture("ocr", "paddle-label-export");
        let region = TextRegion {
            points: [[1., 1.], [6., 1.], [6., 4.], [1., 4.]], transcription: "序列号 A01".into(), difficult: true,
        };
        let annotation = Annotation { kind: "ocr".into(), label_id: None, score: None, source: "manual".into(),
            data: serde_json::to_value(&region).unwrap() };
        for id in 1..=2 {
            annotations::save(&project, id, std::slice::from_ref(&annotation)).unwrap();
        }
        let result = dataset::export(&project, &options(&base, Format::Ocr, "out"), &|_, _| {}).unwrap();
        assert_eq!((result.train, result.val, result.boxes), (1, 1, 2));
        let reopened = Project::create(&base, "reimport", "ocr").unwrap();
        let imported = import_ocr(&reopened, &base.join("out"), &|_, _| {}).unwrap();
        assert_eq!(imported.boxes, 2);
        let splits = dataset::split_summary(&reopened, None).unwrap();
        assert_eq!((splits.train, splits.val), (1, 1));
        assert_eq!(annotations::load(&reopened, 1).unwrap().annotations[0].data, annotation.data);
        drop(reopened);
        drop(project);
        fs::remove_dir_all(base).unwrap();
    }

    #[test]
    fn recognition_exports_cropped_jpgs_and_tab_separated_labels() {
        let (base, project) = fixture("ocr", "ocr-recognition-export");
        let region = |points, text, source: &str| Annotation {
            kind: "ocr".into(),
            data: serde_json::json!({ "points": points, "transcription": text, "difficult": false }),
            label_id: None,
            score: None,
            source: source.into(),
        };
        let quad = [[1, 1], [4, 1], [4, 3], [1, 3]];
        let first = region(quad, "1", "manual");
        let second = region([[1, 4], [6, 4], [6, 6], [1, 6]], "第二 行", "manual");
        let third = region(quad, "2", "manual");
        annotations::save(&project, 1, &[first, second, region(quad, " ", "manual")]).unwrap();
        annotations::save(&project, 2, &[third]).unwrap();
        annotations::save_predictions(&project, 3, &[region(quad, "未确认", "model")]).unwrap();
        dataset::set_split(&project, &[1], "train").unwrap();
        dataset::set_split(&project, &[2], "val").unwrap();

        let opts = options(&base, Format::OcrRecognition, "recognition");
        let result = dataset::export(&project, &opts, &|_, _| {}).unwrap();
        let out = &opts.out_dir;
        assert_eq!((result.images, result.train, result.val, result.test), (3, 2, 1, 0));
        assert_eq!(fs::read_to_string(out.join("train.txt")).unwrap(), "train/1__box_1.jpg\t1\ntrain/1__box_2.jpg\t第二 行\n");
        assert_eq!(fs::read_to_string(out.join("val.txt")).unwrap(), "val/2.jpg\t2\n");
        for (file, size) in [("train/1__box_1.jpg", (4, 3)), ("train/1__box_2.jpg", (6, 3)), ("val/2.jpg", (4, 3))] {
            let reader = image::ImageReader::open(out.join(file)).unwrap().with_guessed_format().unwrap();
            assert_eq!(reader.format(), Some(image::ImageFormat::Jpeg));
            assert_eq!(reader.into_dimensions().unwrap(), size);
        }
        assert!(!out.join("images").exists());
        assert!(!out.join("test.txt").exists());

        annotations::save(&project, 2, &[region(quad, "A\tB", "manual")]).unwrap();
        let invalid = options(&base, Format::OcrRecognition, "invalid");
        assert!(dataset::export(&project, &invalid, &|_, _| {}).is_err());
        assert!(!invalid.out_dir.exists());
        drop(project);
        fs::remove_dir_all(base).unwrap();
    }

    #[test]
    fn recognition_disambiguates_identical_source_names_by_content() {
        let base = temp("ocr-recognition-name-conflicts");
        let project = Project::create(&base, "project", "ocr").unwrap();
        let mut sources = Vec::new();
        for (folder, color) in [("first", 10), ("second", 50)] {
            let dir = base.join(folder);
            fs::create_dir(&dir).unwrap();
            let path = dir.join("scan.png");
            RgbImage::from_pixel(8, 8, Rgb([color, 0, 0])).save(&path).unwrap();
            sources.push(path);
        }
        let (_, ids) = images::import_mapped(&project, &sources, false, &|_, _| {}).unwrap();
        let mut expected = Vec::new();
        for (n, src) in sources.iter().enumerate() {
            let id = ids[src];
            let text = format!("text-{n}");
            let ann = Annotation {
                kind: "ocr".into(), label_id: None, source: "manual".into(), score: None,
                data: serde_json::json!({ "points": [[0, 0], [7, 0], [7, 7], [0, 7]], "transcription": text }),
            };
            annotations::save(&project, id, &[ann]).unwrap();
            dataset::set_split(&project, &[id], "train").unwrap();
            let (_, hash) = images::locate(&project, id).unwrap();
            let suffix = blake3::hash(hash.as_bytes()).to_hex();
            expected.push(format!("train/scan__{}.jpg\t{text}", &suffix[..16]));
        }
        let opts = options(&base, Format::OcrRecognition, "recognition");
        let result = dataset::export(&project, &opts, &|_, _| {}).unwrap();
        let manifest = fs::read_to_string(opts.out_dir.join("train.txt")).unwrap();
        let mut lines = manifest.lines().collect::<Vec<_>>();
        lines.sort_unstable();
        expected.sort_unstable();
        assert_eq!(lines, expected);
        assert_eq!(result.train, 2);
        for line in lines {
            assert!(opts.out_dir.join(line.split_once('\t').unwrap().0).is_file());
        }
        drop(project);
        fs::remove_dir_all(base).unwrap();
    }

    #[test]
    fn ocr_crop_preview_follows_the_unsaved_corner_order() {
        let (base, project) = fixture("ocr", "ocr-crop-preview");
        let source = base.join("orientation.png");
        let raster = RgbImage::from_fn(16, 12, |x, y| Rgb([x as u8 * 10, y as u8 * 15, 0]));
        raster.save(&source).unwrap();
        let (_, mapping) = images::import_mapped(&project, std::slice::from_ref(&source), true, &|_, _| {}).unwrap();
        let id = mapping[&source];
        let points = [[4., 2.], [12., 3.], [11., 9.], [3., 8.]];

        let preview = image::load_from_memory(&crop_preview(&project, id, points).unwrap()).unwrap().into_rgb8();
        let (crop, source) = region_crop(&project, id, points).unwrap();
        assert_eq!(preview, crop.apply(&source));
        let rotated = [points[2], points[3], points[0], points[1]];
        let preview = image::load_from_memory(&crop_preview(&project, id, rotated).unwrap()).unwrap().into_rgb8();
        assert_eq!(preview.get_pixel(0, 0), raster.get_pixel(11, 9));
        assert_eq!(preview.get_pixel(preview.width() - 1, preview.height() - 1), raster.get_pixel(4, 2));
        assert!(crop_preview(&project, id, [points[0], points[2], points[1], points[3]]).is_err());
        assert!(annotations::load(&project, id).unwrap().annotations.is_empty());

        drop(project);
        fs::remove_dir_all(base).unwrap();
    }

    #[test]
    fn skewed_ocr_quad_maps_each_corner_to_the_crop() {
        let source = RgbImage::from_fn(10, 10, |x, y| Rgb([x as u8 * 15, y as u8 * 15, 0]));
        let points = [[2., 1.], [8., 2.], [6., 7.], [1., 6.]];
        let crop = TextCrop::new(points).unwrap().apply(&source);
        let corners = [(0, 0), (crop.width() - 1, 0), (crop.width() - 1, crop.height() - 1), (0, crop.height() - 1)];
        for ((x, y), [sx, sy]) in corners.into_iter().zip(points) {
            assert_eq!(crop.get_pixel(x, y), source.get_pixel(sx as u32, sy as u32));
        }
    }

    #[test]
    fn subprojects_keep_review_prediction_and_export_within_the_import_batch() {
        let (base, project) = fixture("ocr", "ocr-subprojects");
        let first = images::list_batches(&project).unwrap()[0].batch;

        // 将一张图模拟为早期版本导入的数据，再通过项目打开入口升级数据库。
        project.conn.lock().execute_batch(
            "UPDATE images SET batch = 0 WHERE id = 3;
             DROP TABLE import_batches;
             PRAGMA user_version = 7;",
        ).unwrap();
        let root = project.root.clone();
        drop(project);
        let project = Project::open(&root).unwrap();

        let source = base.join("new.png");
        RgbImage::from_pixel(8, 8, Rgb([8, 2, 3])).save(&source).unwrap();
        let imported = images::import(&project, std::slice::from_ref(&source), true, &|_, _| {}).unwrap();
        let second = imported.batch.unwrap();
        assert!(second > first);
        let duplicate = images::import(&project, &[source], true, &|_, _| {}).unwrap();
        assert_eq!((duplicate.duplicated, duplicate.batch), (1, None));
        images::rename_batch(&project, second, " 第二次采集 ").unwrap();
        let batches = images::list_batches(&project).unwrap();
        assert_eq!(batches.iter().map(|b| (b.batch, b.count)).collect::<Vec<_>>(), [(second, 1), (first, 2), (0, 1)]);
        assert_eq!(batches[0].name.as_deref(), Some("第二次采集"));
        assert_eq!(ocr_review_items(&project, Some(0)).unwrap()[0].id, 3);

        let targets = training::prelabel_targets(&project, Some(second)).unwrap();
        let picked = targets[0].0;
        assert_eq!(targets.len(), 1);
        let review = ocr_review_items(&project, Some(second)).unwrap();
        assert_eq!(review.iter().map(|item| item.id).collect::<Vec<_>>(), [picked]);
        for (id, text) in [(1, "previous batch"), (picked, "current batch")] {
            let annotation = Annotation {
                kind: "ocr".into(), label_id: None, score: None, source: "manual".into(),
                data: serde_json::json!({
                    "points": [[0, 0], [7, 0], [7, 7], [0, 7]],
                    "transcription": text, "difficult": false
                }),
            };
            annotations::confirm_ocr(&project, id, &[annotation]).unwrap();
        }

        let mut opts = options(&base, Format::OcrRecognition, "isolated");
        opts.batch = Some(second);
        dataset::export(&project, &opts, &|_, _| {}).unwrap();
        assert_eq!(fs::read_to_string(opts.out_dir.join("train.txt")).unwrap(), "train/new.jpg\tcurrent batch\n");
        assert_eq!(dataset::split_summary(&project, Some(first)).unwrap().unset, 1);
        assert_eq!(dataset::split_summary(&project, Some(second)).unwrap().train, 1);

        drop(project);
        let reopened = Project::open(&root).unwrap();
        assert_eq!(images::list_batches(&reopened).unwrap()[0].name.as_deref(), Some("第二次采集"));
        drop(reopened);
        fs::remove_dir_all(base).unwrap();
    }

    #[test]
    fn ocr_review_queue_and_explicit_confirmation() {
        let (base, project) = fixture("ocr", "ocr-review-queue");
        let mut region = Annotation {
            kind: "ocr".into(),
            data: serde_json::json!({
                "points": [[0, 0], [7, 0], [7, 7], [0, 7]],
                "transcription": "GCR15",
                "difficult": true
            }),
            label_id: None,
            score: None,
            source: "model".into(),
        };
        annotations::save_predictions(&project, 2, std::slice::from_ref(&region)).unwrap();
        let before = ocr_review_items(&project, None).unwrap();
        assert_eq!(before.iter().map(|item| item.id).collect::<Vec<_>>(), [1, 2, 3]);
        assert_eq!(before[1].status, "todo");
        assert_eq!(before[1].regions, 1);
        assert_eq!(before[1].text, "GCR15");
        assert!(before[1].difficult);

        region.source = "manual".into();
        let mut invalid = region.clone();
        invalid.data["points"][0] = serde_json::json!([-10, 0]);
        assert!(annotations::confirm_ocr(&project, 2, &[invalid]).is_err());
        assert_eq!(annotations::load(&project, 2).unwrap().status, "todo");

        assert_eq!(annotations::confirm_ocr(&project, 1, &[]).unwrap(), "labeled");
        region.data["transcription"] = serde_json::json!("GCR18");
        annotations::confirm_ocr(&project, 2, &[region]).unwrap();
        let after = ocr_review_items(&project, None).unwrap();
        assert_eq!(after[0].status, "labeled");
        assert_eq!(after[0].regions, 0);
        assert_eq!(after[1].status, "labeled");
        assert_eq!(after[1].text, "GCR18");
        assert!(after[1].difficult);
        assert_eq!(after[2].status, "todo");
        drop(project);
        fs::remove_dir_all(base).unwrap();
    }
}
