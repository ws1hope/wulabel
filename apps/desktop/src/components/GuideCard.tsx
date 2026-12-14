import { useState } from "react";
import { App, Button } from "antd";
import { CheckOutlined, CloseOutlined, ReadOutlined } from "@ant-design/icons";
import { api, errText, isClsTask, ProjectSummary, RecentProject } from "../api";
import { PageKey, prefs, useApp } from "../store";
import { currentLang, t } from "../i18n";

/** 官网教程：中文在根目录，其他语言在 /<语言>/ 下 */
export const guideUrl = () => {
  const l = currentLang();
  return `https://wulabel.xiaowuiot.com/${l === "zh" ? "" : l + "/"}guide.html`;
};

export default function GuideCard({
  hasProject,
  latest,
  summary,
  onNewProject,
}: {
  hasProject: boolean;
  latest?: RecentProject | null;
  summary?: ProjectSummary | null;
  onNewProject: () => void;
}) {
  const [hidden, setHidden] = useState(prefs.get("guideHidden", "0") === "1");
  const setPage = useApp((s) => s.setPage);
  const setProject = useApp((s) => s.setProject);
  const openPath = useApp((s) => s.project?.path);
  const { message } = App.useApp();
  const task = latest?.task;

  /** 打开最近的项目，去它的某个页面 */
  const go = async (page: PageKey) => {
    if (!latest) return;
    try {
      if (openPath !== latest.path) setProject(await api.openProject(latest.path));
      setPage(page);
    } catch (e) {
      message.error(errText(e));
    }
  };
  const goBtn = (page: PageKey, text: string) =>
    latest ? (
      <Button size="small" type="primary" onClick={() => go(page)}>
        {text}
      </Button>
    ) : null;

  if (hidden) {
    return (
      <div style={{ textAlign: "right", marginBottom: 8 }}>
        <Button
          size="small"
          type="link"
          onClick={() => {
            prefs.set("guideHidden", "0");
            setHidden(false);
          }}
        >
          {t("显示新手引导")}
        </Button>
      </div>
    );
  }

  const imported = !!summary && summary.images > 0;
  const labeled = !!summary && summary.labeled > 0;
  const steps = [
    {
      title: t("新建项目"),
      description: t("选择目标检测、实例分割、语义分割或 OCR"),
      done: hasProject,
      action: hasProject ? null : (
        <Button size="small" type="primary" onClick={onNewProject}>
          {t("新建项目")}
        </Button>
      ),
    },
    {
      title: t("导入图片"),
      description: isClsTask(task)
        ? t("已经按类别分好文件夹的，导入时可以直接按文件夹名标好")
        : t("图片、文件夹、视频抽帧、摄像头采集，或导入已有数据集"),
      done: imported,
      action: imported ? null : goBtn("data", t("去导入")),
    },
    { title: t("预标注和修正"), description: t("可以手工标注，或导入 ONNX 模型后检查预标注结果"), done: labeled, action: imported ? goBtn("annotate", t("去标注")) : null },
    { title: t("导出数据集"), description: t("按项目任务选择格式和划分比例"), done: false, action: labeled ? goBtn("data", t("去数据页")) : null },
  ];
  const current = steps.findIndex((s) => !s.done);

  return (
    <div className="card" style={{ marginBottom: 16 }}>
      <div className="row" style={{ justifyContent: "space-between", marginBottom: 12, alignItems: "flex-start" }}>
        <div>
          <h2 style={{ fontSize: 15, margin: 0 }}>{t("第一次用？从新建项目开始")}</h2>
          <div className="dim" style={{ fontSize: 12, marginTop: 2 }}>
            {t("导入图片 → 预标注 → 确认 → 导出数据集")}
          </div>
        </div>
        <div className="row" style={{ flexWrap: "nowrap" }}>
          <Button size="small" icon={<ReadOutlined />} onClick={() => api.openUrl(guideUrl()).catch(() => {})}>
            {t("看使用教程")}
          </Button>
          <Button
            size="small"
            type="text"
            icon={<CloseOutlined />}
            title={t("不再显示")}
            onClick={() => {
              prefs.set("guideHidden", "1");
              setHidden(true);
            }}
          />
        </div>
      </div>
      {/* 自动换行的网格：宽屏一行六步，窗口窄或文字长（英文等）时排成两三行，不会挤在一起 */}
      <div className="guide-steps">
        {steps.map((s, i) => (
          <div key={s.title} className={"guide-step" + (s.done ? " done" : i === current ? " cur" : "")}>
            <div className="n">{s.done ? <CheckOutlined /> : i + 1}</div>
            <div style={{ minWidth: 0 }}>
              <div className="tt">{s.title}</div>
              <div className="dd">{s.description}</div>
              {s.action && <div style={{ marginTop: 6 }}>{s.action}</div>}
            </div>
          </div>
        ))}
      </div>
    </div>
  );
}
