import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import type { PointerEvent as CanvasPointerEvent } from "react";
import { App, Button, Checkbox, Dropdown, Empty, Form, Input, InputNumber, Modal, Progress, Select, Space, Tag } from "antd";
import type { InputRef } from "antd";
import { open } from "@tauri-apps/plugin-dialog";
import { listen } from "../transport";
import {
  Annotation, AnnotationModel, api, errText, ImageAnnotations, imageUrl, ImportProgress,
  ImportBatch, Label, MaskRun, OcrDetector, OcrReviewItem, PixelPoint, ProjectInfo, TextRegion,
} from "../api";
import { useApp } from "../store";
import { t } from "../i18n";
import ProjectBatchSelect from "../components/ProjectBatchSelect";
import OcrCropPreview from "./OcrCropPreview";
import { dragOcrQuad, hitOcrQuad, type Quad } from "./ocrQuadGeometry";
import OcrReviewQueue, { matchesReviewFilter, type ReviewFilter } from "./OcrReviewQueue";
import "./ocr-review.css";

const COLORS = ["#3d8bfd", "#e5534b", "#2fb67c", "#e7a33e", "#9b7bf2", "#14b8a6"];

function decodeMask(annotation: Annotation | undefined, width: number, height: number) {
  const values = new Uint32Array(width * height);
  let offset = 0;
  for (const [label, count] of (annotation?.data as MaskRun[] | undefined) ?? []) {
    values.fill(label, offset, offset + count);
    offset += count;
  }
  return values;
}

function encodeMask(values: Uint32Array): MaskRun[] {
  const runs: MaskRun[] = [];
  let start = 0;
  for (let i = 1; i <= values.length; i++) {
    if (values[i] !== values[start]) {
      runs.push([values[start], i - start]);
      start = i;
    }
  }
  return runs;
}

const defaultModel = (ocr: boolean): AnnotationModel => ({
  model: "", detector: "", detector_type: "whole", detector_confidence: 0.25, dictionary: "", classes: [], normalization: "imagenet", size: ocr ? 320 : 512, height: 48,
});

const detectorType = (model: AnnotationModel | null): OcrDetector =>
  model?.detector_type ?? (model?.detector ? "db" : "whole");

const fullFrame = ({ width, height }: ImageAnnotations): TextRegion["points"] => [
  [0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1],
];

const isFullFrame = (image: ImageAnnotations, region: TextRegion) => fullFrame(image).every(([x, y], i) => {
  const [px, py] = region.points[i];
  return Math.abs(px - x) <= 1 && Math.abs(py - y) <= 1;
});

const summarize = (item: OcrReviewItem, regions: TextRegion[]): OcrReviewItem => ({
  ...item, regions: regions.length, text: (regions[0]?.transcription ?? "").slice(0, 90),
  difficult: regions.some((region) => region.difficult),
});

type QuadDrag = {
  pointerId: number;
  region: number;
  vertex: number | null;
  origin: PixelPoint;
  original: Quad;
  preview: Quad;
};

export default function PixelTextAnnotate({ project }: { project: ProjectInfo }) {
  const ocr = project.task === "ocr";
  const { message, modal } = App.useApp();
  const setPage = useApp((state) => state.setPage);
  const refreshStats = useApp((state) => state.refreshStats);
  const batch = useApp((state) => state.activeBatch);
  const setActiveBatch = useApp((state) => state.setActiveBatch);
  const [batches, setBatches] = useState<ImportBatch[]>([]);
  const [loadingBatch, setLoadingBatch] = useState(true);
  const [ids, setIds] = useState<number[]>([]);
  const [index, setIndex] = useState(0);
  const [queue, setQueue] = useState<OcrReviewItem[]>([]);
  const [filter, setFilter] = useState<ReviewFilter>("pending");
  const [boxEditor, setBoxEditor] = useState(false);
  const [zoom, setZoom] = useState(0);
  const drafts = useRef(new Map<number, TextRegion[]>());
  const ocrInput = useRef<InputRef>(null);
  const saving = useRef(false);
  const [image, setImage] = useState<ImageAnnotations | null>(null);
  const [labels, setLabels] = useState<Label[]>([]);
  const [label, setLabel] = useState(0);
  const [newLabel, setNewLabel] = useState("");
  const [brush, setBrush] = useState(20);
  const [regions, setRegions] = useState<TextRegion[]>([]);
  const [selected, setSelected] = useState<number | null>(null);
  const [vertex, setVertex] = useState<number | null>(null);
  const [points, setPoints] = useState<PixelPoint[]>([]);
  const [drawingBox, setDrawingBox] = useState(false);
  const [dirty, setDirty] = useState(false);
  const [working, setWorking] = useState(false);
  const [recognizing, setRecognizing] = useState<number | null>(null);
  const [progress, setProgress] = useState<ImportProgress | null>(null);
  const [editingModel, setEditingModel] = useState(false);
  const [configured, setConfigured] = useState<AnnotationModel | null>(null);
  const [model, setModel] = useState(() => defaultModel(ocr));
  const [classes, setClasses] = useState("");
  const raster = useRef<Uint32Array | null>(null);
  const overlay = useRef<HTMLCanvasElement>(null);
  const lastPoint = useRef<PixelPoint | null>(null);
  const quadDrag = useRef<QuadDrag | null>(null);
  const imageId = ids[index];

  useEffect(() => {
    let active = true;
    Promise.all([api.listLabels(), api.annotationModel()]).then(([labels, config]) => {
      if (!active) return;
      setLabels(labels);
      setLabel(labels[0]?.id ?? 0);
      setConfigured(config);
    }).catch((error) => { if (active) message.error(errText(error)); });
    return () => { active = false; };
  }, [project.path, message]);

  useEffect(() => {
    let active = true;
    api.listImportBatches().then((incoming) => {
      if (!active) return;
      setBatches((current) => {
        const empty = current.find((entry) => entry.batch === batch);
        if (empty && !incoming.some((entry) => entry.batch === batch)) {
          return [...incoming, { ...empty, count: 0 }];
        }
        return incoming;
      });
    }).catch((error) => { if (active) message.error(errText(error)); });
    return () => { active = false; };
  }, [project.path, project.stats.total, batch, message]);

  useEffect(() => {
    let active = true;
    const items = ocr
      ? api.ocrReviewItems(batch).then((review) => ({ ids: review.map((item) => item.id), review }))
      : api.listImageIds(null, null, batch).then((ids) => ({ ids, review: [] as OcrReviewItem[] }));
    items.then((images) => {
      if (!active) return;
      const focus = useApp.getState().takeFocusImage();
      const pending = images.review.find((item) => item.status === "todo");
      const current = images.review.find((item) => item.id === focus) ?? pending;
      setIds(images.ids);
      setQueue(images.review);
      setFilter(current?.status === "todo" ? "pending" : "all");
      const target = focus != null && images.ids.includes(focus) ? focus : current?.id;
      setIndex(target == null ? 0 : Math.max(0, images.ids.indexOf(target)));
    }).catch((error) => { if (active) message.error(errText(error)); }).finally(() => {
      if (active) setLoadingBatch(false);
    });
    return () => { active = false; };
  }, [project.path, message, ocr, batch]);

  const switchBatch = (next: number | null) => {
    if (working || saving.current || quadDrag.current || next === batch) return;
    const switchScope = () => {
      setLoadingBatch(true);
      setImage(null);
      setIds([]);
      setQueue([]);
      setIndex(0);
      setDirty(false);
      setActiveBatch(next);
    };
    if (dirty && image) {
      if (!ocr) {
        modal.confirm({ title: t("放弃未保存的标注修改？"), onOk: switchScope });
        return;
      }
      drafts.current.set(image.id, regions);
    }
    switchScope();
  };

  const useImage = useCallback((current: ImageAnnotations) => {
    quadDrag.current = null;
    const draft = ocr ? drafts.current.get(current.id) : undefined;
    raster.current = ocr ? null : decodeMask(current.annotations.find((a) => a.type === "mask"), current.width, current.height);
    setImage(current);
    setRegions(draft ?? current.annotations.filter((a) => a.type === "ocr").map((a) => a.data as TextRegion));
    setPoints([]);
    setDrawingBox(false);
    setSelected(null);
    setVertex(null);
    setBoxEditor(false);
    setDirty(draft !== undefined);
  }, [ocr]);

  useEffect(() => {
    if (imageId == null) return;
    let active = true;
    setImage(null);
    api.loadAnnotations(imageId).then((current) => {
      if (active) useImage(current);
    }).catch((error) => message.error(errText(error)));
    return () => { active = false; };
  }, [imageId, message, useImage]);

  useEffect(() => {
    if (!working) return;
    const unlisten = listen<ImportProgress>("prelabel-progress", (event) => setProgress(event.payload));
    return () => { unlisten.then((stop) => stop()); };
  }, [working]);

  const renderMask = useCallback((x: number, y: number, width: number, height: number) => {
    const canvas = overlay.current;
    const ctx = canvas?.getContext("2d");
    const values = raster.current;
    if (!canvas || !ctx || !values || width <= 0 || height <= 0) return;
    const pixels = ctx.createImageData(width, height);
    const colors = new Map(labels.map((l) => [l.id, Number.parseInt(l.color.replace("#", ""), 16)]));
    for (let row = 0; row < height; row++) {
      for (let col = 0; col < width; col++) {
        const color = colors.get(values[(y + row) * canvas.width + x + col]);
        if (color == null) continue;
        const i = 4 * (row * width + col);
        pixels.data[i] = color >> 16;
        pixels.data[i + 1] = (color >> 8) & 255;
        pixels.data[i + 2] = color & 255;
        pixels.data[i + 3] = 125;
      }
    }
    ctx.putImageData(pixels, x, y);
  }, [labels]);

  const renderOverlay = useCallback(() => {
    const canvas = overlay.current;
    const ctx = canvas?.getContext("2d");
    if (!canvas || !ctx || !image) return;
    if (!ocr) {
      renderMask(0, 0, canvas.width, canvas.height);
      return;
    }
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    const unit = Math.max(1, canvas.width / Math.max(1, canvas.clientWidth));
    const draw = (path: PixelPoint[], color: string, close: boolean) => {
      if (path.length === 0) return;
      ctx.lineWidth = 2 * unit;
      ctx.strokeStyle = color;
      ctx.fillStyle = color;
      ctx.beginPath();
      path.forEach(([x, y], i) => i ? ctx.lineTo(x, y) : ctx.moveTo(x, y));
      if (close) ctx.closePath();
      ctx.stroke();
      for (const [x, y] of path) {
        ctx.beginPath();
        ctx.arc(x, y, 3 * unit, 0, 2 * Math.PI);
        ctx.fill();
      }
    };
    const drawRegion = (region: TextRegion, i: number) => {
      const drag = quadDrag.current;
      const corners = drag?.region === i ? drag.preview : region.points;
      const color = i === selected ? "#e7a33e" : "#27d09c";
      draw(corners, color, true);
      const x = Math.min(Math.max(0, corners[0][0]), Math.max(0, canvas.width - 26 * unit));
      const y = Math.min(Math.max(14 * unit, corners[0][1]), canvas.height - 2 * unit);
      const caption = String(i + 1);
      ctx.font = `bold ${12 * unit}px sans-serif`;
      ctx.strokeStyle = "#15171b";
      ctx.lineWidth = 3 * unit;
      ctx.strokeText(caption, x + 3 * unit, y);
      ctx.fillText(caption, x + 3 * unit, y);
    };
    regions.forEach((r, i) => { if (i !== selected) drawRegion(r, i); });
    if (selected != null && regions[selected]) drawRegion(regions[selected], selected);
    draw(points, "#e7a33e", false);
  }, [image, ocr, points, regions, renderMask, selected]);

  useEffect(renderOverlay, [renderOverlay, boxEditor]);

  const reviewItems = useMemo(() => queue.map((item) => {
    const draft = image?.id === item.id && dirty ? regions : drafts.current.get(item.id);
    return draft ? summarize(item, draft) : item;
  }), [queue, image?.id, dirty, regions, imageId]);
  const visibleItems = reviewItems.filter((item) => matchesReviewFilter(item, filter));
  const previousId = [...visibleItems].reverse().find((item) => item.id < imageId)?.id;
  const nextId = visibleItems.find((item) => item.id > imageId)?.id;
  const canUseQuick = ocr && image != null && detectorType(configured) === "whole"
    && (regions.length === 0 || (regions.length === 1 && isFullFrame(image, regions[0])));
  const quick = canUseQuick && !boxEditor;

  useEffect(() => {
    if (quick && !working && !editingModel) ocrInput.current?.focus({ preventScroll: true });
  }, [quick, image?.id, working, editingModel]);

  const go = (next: number) => {
    if (working || quadDrag.current || next < 0 || next >= ids.length || next === index) return;
    if (ocr) {
      if (dirty && image) drafts.current.set(image.id, regions);
      setImage(null);
      setIndex(next);
    } else if (dirty) {
      modal.confirm({ title: t("放弃未保存的标注修改？"), onOk: () => setIndex(next) });
    } else {
      setIndex(next);
    }
  };

  const goTo = (id: number) => go(ids.indexOf(id));

  const changeFilter = (next: ReviewFilter) => {
    setFilter(next);
    const items = reviewItems.filter((item) => matchesReviewFilter(item, next));
    if (items.length && !items.some((item) => item.id === imageId)) goTo(items[0].id);
  };

  const pointerPosition = (event: CanvasPointerEvent<HTMLCanvasElement>) => {
    const canvas = event.currentTarget;
    const rect = canvas.getBoundingClientRect();
    const scale: PixelPoint = [canvas.width / Math.max(1, rect.width), canvas.height / Math.max(1, rect.height)];
    const point: PixelPoint = [(event.clientX - rect.left) * scale[0], (event.clientY - rect.top) * scale[1]];
    return { point, scale };
  };

  const pointerPoint = (event: CanvasPointerEvent<HTMLCanvasElement>): PixelPoint => {
    const { point: [x, y] } = pointerPosition(event);
    return [
      Math.max(0, Math.min(event.currentTarget.width - 1, x)),
      Math.max(0, Math.min(event.currentTarget.height - 1, y)),
    ];
  };

  const paint = ([x, y]: PixelPoint) => {
    const values = raster.current;
    if (!values || !image) return;
    const [fromX, fromY] = lastPoint.current ?? [x, y];
    const steps = Math.max(1, Math.ceil(Math.hypot(x - fromX, y - fromY) / Math.max(1, brush / 3)));
    for (let i = 0; i <= steps; i++) {
      const cx = fromX + (x - fromX) * i / steps;
      const cy = fromY + (y - fromY) * i / steps;
      for (let iy = Math.max(0, Math.floor(cy - brush)); iy <= Math.min(image.height - 1, cy + brush); iy++) {
        const radius = Math.sqrt(Math.max(0, brush ** 2 - (iy - cy) ** 2));
        const start = iy * image.width + Math.max(0, Math.ceil(cx - radius));
        const end = iy * image.width + Math.min(image.width, Math.floor(cx + radius) + 1);
        values.fill(label, start, end);
      }
    }
    lastPoint.current = [x, y];
    setDirty(true);
    const left = Math.max(0, Math.floor(Math.min(fromX, x) - brush));
    const top = Math.max(0, Math.floor(Math.min(fromY, y) - brush));
    const right = Math.min(image.width, Math.ceil(Math.max(fromX, x) + brush) + 1);
    const bottom = Math.min(image.height, Math.ceil(Math.max(fromY, y) + brush) + 1);
    renderMask(left, top, right - left, bottom - top);
  };

  const editRegion = (i: number, patch: Partial<TextRegion>) => {
    setRegions((previous) => previous.map((region, j) => j === i ? { ...region, ...patch } : region));
    setDirty(true);
  };

  const onPointerDown = (event: CanvasPointerEvent<HTMLCanvasElement>) => {
    if (working || quadDrag.current || event.button !== 0) return;
    const point = pointerPoint(event);
    if (!ocr) {
      event.currentTarget.setPointerCapture(event.pointerId);
      paint(point);
      return;
    }
    if (selected != null && vertex != null) {
      const corners = [...regions[selected].points] as TextRegion["points"];
      corners[vertex] = point;
      editRegion(selected, { points: corners });
      setVertex(null);
    } else if (drawingBox) {
      const next = [...points, point];
      if (next.length < 4) {
        setPoints(next);
      } else {
        setBoxEditor(true);
        setRegions([...regions, { points: next as TextRegion["points"], transcription: "", difficult: false }]);
        setSelected(regions.length);
        setDrawingBox(false);
        setPoints([]);
        setDirty(true);
      }
    } else {
      const { point: origin, scale } = pointerPosition(event);
      const hit = hitOcrQuad(regions, selected, origin, scale);
      setSelected(hit?.region ?? null);
      if (!hit) return;
      const original = regions[hit.region].points;
      event.currentTarget.setPointerCapture(event.pointerId);
      event.currentTarget.style.cursor = hit.vertex == null ? "grabbing" : "move";
      quadDrag.current = { ...hit, origin, original, preview: original, pointerId: event.pointerId };
    }
  };

  const movePointer = (event: CanvasPointerEvent<HTMLCanvasElement>) => {
    if (!ocr) {
      if (lastPoint.current) paint(pointerPoint(event));
      return;
    }
    const canvas = event.currentTarget;
    const { point, scale } = pointerPosition(event);
    const drag = quadDrag.current;
    if (drag) {
      if (event.pointerId !== drag.pointerId) return;
      const delta: PixelPoint = [point[0] - drag.origin[0], point[1] - drag.origin[1]];
      const next = dragOcrQuad(drag.original, drag.vertex, delta, canvas.width, canvas.height);
      if (next) {
        drag.preview = next;
        renderOverlay();
      }
      return;
    }
    const hit = working || drawingBox || vertex != null ? null : hitOcrQuad(regions, selected, point, scale);
    canvas.style.cursor = hit ? (hit.vertex == null ? "grab" : "move") : "crosshair";
  };

  const finishPointer = (event: CanvasPointerEvent<HTMLCanvasElement>, commit: boolean) => {
    if (!ocr) {
      lastPoint.current = null;
      return;
    }
    const drag = quadDrag.current;
    if (!drag || drag.pointerId !== event.pointerId) return;
    if (commit) movePointer(event);
    quadDrag.current = null;
    event.currentTarget.style.cursor = "crosshair";
    if (commit && drag.preview.some(([x, y], i) => x !== drag.original[i][0] || y !== drag.original[i][1])) {
      editRegion(drag.region, { points: drag.preview });
    } else {
      renderOverlay();
    }
  };

  const save = async (advance = false) => {
    if (!image || image.id !== imageId || working || saving.current || quadDrag.current) return;
    saving.current = true;
    setWorking(true);
    try {
      const annotations: Annotation[] = ocr
        ? regions.map((data) => ({ type: "ocr", data, labelId: null, source: "manual" }))
        : [{ type: "mask", data: encodeMask(raster.current!), labelId: null, source: "manual" }];
      if (ocr) {
        const status = await api.confirmOcrImage(image.id, annotations);
        drafts.current.delete(image.id);
        setDirty(false);
        setImage({ ...image, status, annotations });
        setQueue((items) => items.map((item) => item.id === image.id ? { ...summarize(item, regions), status } : item));
        if (advance) {
          const pending = visibleItems.filter((item) => item.id !== image.id && item.status === "todo");
          const next = pending.find((item) => item.id > image.id) ?? pending[0];
          if (next) {
            setIndex(ids.indexOf(next.id));
            setImage(null);
          } else {
            message.success(t("当前筛选下的待确认图片已复核完毕"));
          }
        } else {
          message.success(t("已保存"));
        }
        void refreshStats().catch(() => {});
      } else {
        const status = await api.saveAnnotations(image.id, annotations);
        if (status === "todo") await api.setImageStatus(image.id, "labeled");
        await refreshStats();
        useImage(await api.loadAnnotations(image.id));
        message.success(t("已保存"));
      }
    } catch (error) {
      message.error(errText(error));
    } finally {
      saving.current = false;
      setWorking(false);
    }
  };

  const editQuick = (patch: Partial<TextRegion>) => {
    if (!image) return;
    if (regions.length) {
      editRegion(0, patch);
    } else {
      setRegions([{ points: fullFrame(image), transcription: "", difficult: false, ...patch }]);
      setDirty(true);
    }
  };

  const removeCurrent = () => {
    if (!ocr || !image || image.id !== imageId || working || saving.current || quadDrag.current) return;
    const id = image.id;
    modal.confirm({
      title: t("删除当前图片？"),
      content: (
        <>
          <div style={{ overflowWrap: "anywhere", marginBottom: 6 }}>{image.name}</div>
          {t("图片的标注会一起删除，无法恢复。复制进项目的图片副本会删掉，你电脑上的原图不受影响。")}
        </>
      ),
      okText: t("删除"),
      okButtonProps: { danger: true },
      cancelText: t("取消"),
      autoFocusButton: "cancel",
      afterClose: () => ocrInput.current?.focus({ preventScroll: true }),
      onOk: async () => {
        if (saving.current) return;
        saving.current = true;
        setWorking(true);
        try {
          await api.deleteImages("ids", [id]);
          const remaining = ids.filter((candidate) => candidate !== id);
          const visible = visibleItems.filter((item) => item.id !== id);
          const pending = reviewItems.filter((item) => item.id !== id && item.status === "todo");
          const candidates = visible.length ? visible : pending;
          const next = candidates.find((item) => item.id > id) ?? candidates[candidates.length - 1];
          if (!visible.length) setFilter(pending.length ? "pending" : "all");
          drafts.current.delete(id);
          setDirty(false);
          setImage(null);
          setQueue((items) => items.filter((item) => item.id !== id));
          setIds(remaining);
          setIndex(next ? remaining.indexOf(next.id) : Math.min(index, Math.max(0, remaining.length - 1)));
          message.success(t("已删除当前图片"));
          void refreshStats().catch(() => {});
        } catch (error) {
          message.error(errText(error));
        } finally {
          saving.current = false;
          setWorking(false);
        }
      },
    });
  };

  const addLabel = async () => {
    if (!newLabel.trim()) return;
    try {
      const added = await api.addLabel(newLabel.trim(), COLORS[labels.length % COLORS.length]);
      setLabels(await api.listLabels());
      setLabel(added.id);
      setNewLabel("");
    } catch (error) {
      message.error(errText(error));
    }
  };

  const loadMask = async () => {
    if (!image) return;
    try {
      const path = await open({ filters: [{ name: "PNG", extensions: ["png"] }] });
      if (typeof path !== "string") return;
      const annotation = await api.readSemanticMask(image.id, path);
      raster.current = decodeMask(annotation, image.width, image.height);
      setDirty(true);
      renderOverlay();
    } catch (error) {
      message.error(errText(error));
    }
  };

  const pick = async (key: "model" | "detector" | "dictionary") => {
    const extensions = key === "dictionary" ? ["txt", "yaml", "yml"] : ["onnx"];
    const path = await open({ filters: [{ name: extensions.join(", "), extensions }] });
    if (typeof path === "string") setModel((value) => ({ ...value, [key]: path }));
  };

  const saveModel = async () => {
    const config = { ...model, classes: classes.split("\n").map((line) => line.trim()).filter(Boolean) };
    try {
      await api.saveAnnotationModel(config);
      setConfigured(config);
      setEditingModel(false);
    } catch (error) {
      message.error(errText(error));
    }
  };

  const predict = async (allPending: boolean) => {
    if (!image || !configured || dirty || working) return;
    setWorking(true);
    setProgress({ done: 0, total: 0 });
    try {
      const result = await api.predictAnnotations(allPending ? null : image.id, batch);
      setLabels(await api.listLabels());
      useImage(await api.loadAnnotations(image.id));
      if (ocr) setQueue(await api.ocrReviewItems(batch));
      if (result.failed > 0) {
        message.warning(t("已预标注 {ok} 张，失败 {failed} 张：{error}", { ok: result.images, failed: result.failed, error: result.first_error ?? "" }));
      } else if (!allPending && result.images === 0 && ocr && detectorType(configured) !== "whole") {
        message.info(t("未定位到可识别的区域"));
      } else {
        message.success(t("已预标注 {n} 张", { n: result.images }));
      }
    } catch (error) {
      message.error(errText(error));
    } finally {
      setWorking(false);
      setProgress(null);
    }
  };

  const recognizeRegion = async (i: number) => {
    if (!image || image.id !== imageId || !configured || working || saving.current || quadDrag.current || !regions[i]) return;
    saving.current = true;
    setRecognizing(i);
    setWorking(true);
    try {
      const text = await api.recognizeOcrCrop(image.id, regions[i].points);
      if (text.trim()) {
        editRegion(i, { transcription: text });
      } else {
        message.info(t("未识别到文字"));
      }
    } catch (error) {
      message.error(errText(error));
    } finally {
      setWorking(false);
      setRecognizing(null);
      saving.current = false;
    }
  };

  const openModel = () => {
    const initial = configured ?? defaultModel(ocr);
    setModel({ ...initial, detector_type: detectorType(initial), detector_confidence: initial.detector_confidence ?? 0.25 });
    setClasses(initial.classes.join("\n"));
    setEditingModel(true);
  };
  const localization = detectorType(model);
  const yolo = localization === "yolo_detect" || localization === "yolo_segment";
  const canSaveModel = !!model.model && (!ocr || (!!model.dictionary && (localization === "whole" || !!model.detector)));
  const canPredict = !working && !dirty && !!configured;
  const canPredictCurrent = canPredict && image?.status === "todo" && image.annotations.length === 0;
  const progressBar = progress && <Progress size="small" percent={progress.total ? Math.round(progress.done * 100 / progress.total) : 0} status="active" />;
  const removeImageButton = (
    <Button danger disabled={working} onClick={removeCurrent}>{t("删除当前图片")}</Button>
  );

  const canvas = image && (
    <div style={{ position: "relative", width: ocr ? `min(100%, ${58 * image.width / image.height}vh)` : "100%" }}>
      <img src={imageUrl(project.path, image.id)} alt={image.name} draggable={false}
        style={{ display: "block", width: "100%", height: "auto" }} />
      <canvas ref={overlay} width={image.width} height={image.height}
        aria-label={ocr ? t("文字标注画布") : t("掩膜画布")}
        style={{ position: "absolute", inset: 0, width: "100%", height: "100%", touchAction: "none", cursor: "crosshair" }}
        onPointerDown={onPointerDown}
        onPointerMove={movePointer}
        onPointerUp={(event) => finishPointer(event, true)}
        onPointerCancel={(event) => finishPointer(event, false)}
        onLostPointerCapture={(event) => finishPointer(event, false)}
      />
    </div>
  );

  const regionsEditor = (
    <Space direction="vertical" style={{ width: "100%" }}>
      <Button block disabled={working} onClick={() => {
        setPoints([]);
        setVertex(null);
        setDrawingBox(!drawingBox);
      }}>{drawingBox ? t("取消画框") : t("新增四点框")}</Button>
      {drawingBox ? <span>{t("按左上、右上、右下、左下顺序点四个角")} ({points.length}/4)</span>
        : regions.length > 0 && <span className="dim">{t("拖动角点调整四点框，拖动框内可整体移动。")}</span>}
      {image && regions.map((region, i) => (
        <div className="ocr-region-row" key={i} onFocus={() => setSelected(i)}>
          <div className="ocr-region-text">
            <span className="dim">{i + 1}</span>
            <Input value={region.transcription} disabled={working} placeholder={t("识别文本")}
              aria-label={t("第 {n} 个框的识别文字", { n: i + 1 })}
              onChange={(event) => editRegion(i, { transcription: event.target.value })} />
            <Button loading={recognizing === i} disabled={!configured || drawingBox || vertex != null || (working && recognizing !== i)}
              aria-label={t("重新识别第 {n} 个框", { n: i + 1 })} onClick={() => recognizeRegion(i)}>
              {t("重新识别")}
            </Button>
          </div>
          <div className="ocr-region-crop-tools">
            <span className="dim">{t("OCR 裁剪图")}</span>
            <Button size="small" disabled={working || drawingBox} onClick={() => {
              const [a, b, c, d] = region.points;
              setVertex(null);
              editRegion(i, { points: [c, d, a, b] });
            }}>{t("旋转 180°")}</Button>
          </div>
          <OcrCropPreview imageId={image.id} points={region.points} index={i} />
          <Checkbox checked={region.difficult} disabled={working}
            onChange={(event) => editRegion(i, { difficult: event.target.checked })}>{t("难例")}</Checkbox>
          <Button size="small" danger type="link" disabled={working} onClick={() => {
            setBoxEditor(true);
            setRegions(regions.filter((_, j) => i !== j));
            setSelected(null);
            setVertex(null);
            setDirty(true);
          }}>{t("删除")}</Button>
          {selected === i && <Space size={4}>
            {region.points.map((_, n) => <Button key={n} size="small" disabled={working}
              type={vertex === n ? "primary" : "default"} onClick={() => {
                setDrawingBox(false);
                setPoints([]);
                setVertex(n);
              }}>{n + 1}</Button>)}
          </Space>}
          {selected === i && vertex != null && <div className="dim">{t("在图上点击顶点的新位置")}</div>}
        </div>
      ))}
    </Space>
  );

  const batchSelector = (
    <div className="row" style={{ gap: 8 }}>
      <span>{t("子项目")}</span>
      <ProjectBatchSelect batches={batches} value={batch} onChange={switchBatch} disabled={working || loadingBatch} />
    </div>
  );

  return (
    <div className={ocr ? "page ocr-review-page" : "page"}>
      {ocr ? (
        <div className="ocr-review-toolbar">
          {batchSelector}
          <Button disabled={working || previousId == null} onClick={() => previousId != null && goTo(previousId)}>{t("上一张")}</Button>
          <span>{ids.length ? `${index + 1} / ${ids.length}` : "0 / 0"}</span>
          <Button disabled={working || nextId == null} onClick={() => nextId != null && goTo(nextId)}>{t("下一张")}</Button>
          {image && <span className="ocr-review-filename dim" title={image.name}>{image.name}</span>}
          {dirty ? <Tag color="gold">{t("未保存")}</Tag>
            : image?.status === "todo" && image.annotations.length > 0 ? <Tag color="gold">{t("预标注待确认")}</Tag> : null}
          <div className="ocr-review-actions">
            {canUseQuick && <Button disabled={working} onClick={() => {
              setDrawingBox(false);
              setPoints([]);
              setVertex(null);
              setBoxEditor((show) => !show);
            }}>
              {quick ? t("编辑四点框") : t("返回文字复核")}
            </Button>}
            <Dropdown trigger={["click"]} menu={{
              items: [
                { key: "model", label: configured
                  ? `${t("配置 ONNX 模型")} · ${configured.model.split(/[\\/]/).pop()}`
                  : t("配置 ONNX 模型"), disabled: working },
                { key: "current", label: t("预标注当前图"), disabled: !canPredictCurrent },
                { key: "batch", label: t("批量预标注"), disabled: !canPredict || !image },
              ],
              onClick: ({ key }) => key === "model" ? openModel() : void predict(key === "batch"),
            }}>
              <Button disabled={working}>{t("模型与预标注")} ▾</Button>
            </Dropdown>
          </div>
        </div>
      ) : (
        <div className="row" style={{ gap: 8, marginBottom: 12 }}>
          {batchSelector}
          <Button disabled={working || index === 0} onClick={() => go(index - 1)}>{t("上一张")}</Button>
          <span>{ids.length ? `${index + 1} / ${ids.length}` : "0 / 0"}</span>
          <Button disabled={working || index + 1 >= ids.length} onClick={() => go(index + 1)}>{t("下一张")}</Button>
          {image && <span>{image.name}</span>}
          {image?.status === "todo" && image.annotations.length > 0 && <Tag color="gold">{t("预标注待确认")}</Tag>}
          <Button type="primary" disabled={!image || working} onClick={() => save()}>{t("保存并确认")}</Button>
        </div>
      )}
      {ocr && progressBar}
      {!image ? (
        <Empty description={loadingBatch || ids.length ? t("正在加载图片…") : t("还没有图片")}>
          {!loadingBatch && !ids.length && <Button onClick={() => setPage("data")}>{t("去数据页")}</Button>}
        </Empty>
      ) : ocr ? (
        quick ? (
          <div className="ocr-review-work ocr-quick">
            <div className="ocr-quick-preview">
              <img className={zoom ? undefined : "is-fit"} src={imageUrl(project.path, image.id)} alt={image.name} draggable={false}
                style={{ width: image.width * (zoom || 3) }} />
            </div>
            <section className="card ocr-quick-edit">
              <div className="ocr-review-actions" style={{ justifyContent: "space-between" }}>
                <label htmlFor="ocr-review-text">{t("识别文字")}</label>
                <Select
                  size="small"
                  aria-label={t("预览缩放")}
                  value={zoom}
                  onChange={setZoom}
                  options={[{ value: 0, label: t("适应窗口") }, ...[1, 2, 4, 8].map((scale) => ({ value: scale, label: `${scale * 100}%` }))]}
                />
              </div>
              <Input
                ref={ocrInput}
                id="ocr-review-text"
                spellCheck={false}
                disabled={working}
                value={regions[0]?.transcription ?? ""}
                onChange={(event) => editQuick({ transcription: event.target.value })}
                onPressEnter={(event) => {
                  if (event.nativeEvent.isComposing || event.keyCode === 229 || event.repeat) return;
                  event.preventDefault();
                  void save(true);
                }}
              />
              <div className="ocr-review-actions">
                <Checkbox checked={regions[0]?.difficult ?? false} disabled={working}
                  onChange={(event) => editQuick({ difficult: event.target.checked })}>{t("难例")}</Checkbox>
                <Button type="primary" loading={working && !progress} disabled={working} onClick={() => save(true)}>
                  {t("确认并下一张")}
                </Button>
                <span className="dim">↵ Enter</span>
                {removeImageButton}
              </div>
            </section>
          </div>
        ) : (
          <div className="ocr-review-work ocr-box-work">
            <div className="ocr-box-preview">{canvas}</div>
            <section className="card ocr-region-editor">
              <div className="ocr-review-actions">
                <Button type="primary" disabled={working || drawingBox || vertex != null} onClick={() => save(true)}>{t("确认并下一张")}</Button>
                <Button disabled={working || drawingBox || vertex != null} onClick={() => save()}>{t("保存并确认")}</Button>
                {removeImageButton}
              </div>
              {regionsEditor}
            </section>
          </div>
        )
      ) : (
        <div style={{ display: "grid", gridTemplateColumns: "minmax(0, 1fr) 310px", gap: 16, alignItems: "start" }}>
          {canvas}
          <div>
            <section className="card" style={{ marginBottom: 12 }}>
              <Space direction="vertical" style={{ width: "100%" }}>
                <Button block disabled={working} onClick={openModel}>{t("配置 ONNX 模型")}</Button>
                {configured && <span className="dim">{configured.model.split(/[\\/]/).pop()}</span>}
                <Space wrap>
                  <Button disabled={!canPredictCurrent} onClick={() => predict(false)}>{t("预标注当前图")}</Button>
                  <Button disabled={!canPredict} onClick={() => predict(true)}>{t("批量预标注")}</Button>
                </Space>
                {progressBar}
              </Space>
            </section>
            <section className="card">
              <Space direction="vertical" style={{ width: "100%" }}>
                  <Select value={label} onChange={setLabel} style={{ width: "100%" }}
                    options={[{ value: 0, label: t("背景 / 橡皮擦") }, ...labels.map((l) => ({ value: l.id, label: l.name }))]} />
                  <Space>{t("笔刷半径")}<InputNumber min={1} max={300} value={brush} onChange={(v) => setBrush(v ?? 20)} /></Space>
                  <Space.Compact>
                    <Input value={newLabel} onChange={(event) => setNewLabel(event.target.value)} onPressEnter={addLabel} placeholder={t("类别名")} />
                    <Button disabled={working || !newLabel.trim()} onClick={addLabel}>{t("添加")}</Button>
                  </Space.Compact>
                  <Button disabled={working} onClick={loadMask}>{t("导入类别掩膜 PNG")}</Button>
                </Space>
            </section>
          </div>
        </div>
      )}
      {ocr && queue.length > 0 && (
        <OcrReviewQueue items={visibleItems} activeId={imageId} projectPath={project.path} filter={filter}
          pending={queue.filter((item) => item.status === "todo").length} busy={working} onFilter={changeFilter} onSelect={goTo} />
      )}
      <Modal title={t("配置 ONNX 模型")} open={editingModel} onCancel={() => setEditingModel(false)}
        onOk={saveModel} okButtonProps={{ disabled: !canSaveModel }}>
        <Form layout="vertical">
          <Form.Item label={ocr ? t("识别 ONNX（CTC）") : t("语义分割 ONNX")}>
            <Button onClick={() => pick("model")}>{t("选择文件")}</Button>
            <div className="dim">{model.model}</div>
          </Form.Item>
          {ocr ? (
            <>
              <Form.Item label={t("定位方式")}>
                <Select aria-label={t("定位方式")} value={localization}
                  onChange={(detector_type: OcrDetector) => setModel((current) => ({ ...current, detector_type, detector: "" }))}
                  options={[
                    { value: "whole", label: t("整图识别") },
                    { value: "db", label: t("DB 文字定位") },
                    { value: "yolo_detect", label: t("YOLO 目标检测") },
                    { value: "yolo_segment", label: t("YOLO 实例分割") },
                  ]} />
              </Form.Item>
              {localization !== "whole" && (
                <Form.Item label={t("定位 ONNX")} extra={localization === "yolo_segment"
                  ? t("按每个实例掩膜的最小外接旋转矩形裁剪，再识别文字。")
                  : localization === "yolo_detect" ? t("按每个检测框裁剪，再识别文字。") : undefined}>
                  <Button onClick={() => pick("detector")}>{t("选择文件")}</Button>
                  <div className="dim" style={{ overflowWrap: "anywhere" }}>{model.detector}</div>
                </Form.Item>
              )}
              {yolo && (
                <Form.Item label={t("定位置信度阈值")}>
                  <InputNumber aria-label={t("定位置信度阈值")} min={0.01} max={1} step={0.05}
                    value={model.detector_confidence ?? 0.25}
                    onChange={(value) => setModel({ ...model, detector_confidence: value ?? 0.25 })} />
                </Form.Item>
              )}
              <Form.Item label={t("字符字典")}>
                <Button onClick={() => pick("dictionary")}>{t("选择文件")}</Button>
                <div className="dim">{model.dictionary}</div>
              </Form.Item>
              <Form.Item label={t("动态输入高度")}>
                <InputNumber min={8} max={256} value={model.height} onChange={(value) => setModel({ ...model, height: value ?? 48 })} />
              </Form.Item>
            </>
          ) : (
            <>
              <Form.Item label={t("按模型顺序填写前景类别，每行一个，0 为背景")}>
                <Input.TextArea rows={4} value={classes} onChange={(event) => setClasses(event.target.value)} />
              </Form.Item>
              <Form.Item label={t("归一化")}>
                <Select value={model.normalization} onChange={(normalization) => setModel({ ...model, normalization })}
                  options={[{ value: "imagenet", label: "ImageNet" }, { value: "unit", label: "0–1" }]} />
              </Form.Item>
            </>
          )}
          <Form.Item label={ocr ? t("动态输入宽度") : t("动态输入尺寸")}>
            <InputNumber min={32} max={4096} value={model.size} onChange={(value) => setModel({ ...model, size: value ?? 512 })} />
          </Form.Item>
        </Form>
      </Modal>
    </div>
  );
}
