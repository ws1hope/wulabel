import { useEffect, useRef, useState } from "react";
import { Button, Empty, Segmented } from "antd";
import { OcrReviewItem, thumbUrl } from "../api";
import { t } from "../i18n";

export type ReviewFilter = "pending" | "difficult" | "all";

export function matchesReviewFilter(item: OcrReviewItem, filter: ReviewFilter) {
  return filter === "all" || (filter === "pending" ? item.status === "todo" : item.difficult);
}

const PAGE_SIZE = 24;

export default function OcrReviewQueue({
  items, activeId, projectPath, filter, pending, busy, onFilter, onSelect,
}: {
  items: OcrReviewItem[];
  activeId: number | undefined;
  projectPath: string;
  filter: ReviewFilter;
  pending: number;
  busy: boolean;
  onFilter: (filter: ReviewFilter) => void;
  onSelect: (id: number) => void;
}) {
  const [page, setPage] = useState(0);
  const list = useRef<HTMLDivElement>(null);
  const activeIndex = items.findIndex((item) => item.id === activeId);
  const activePage = activeIndex < 0 ? -1 : Math.floor(activeIndex / PAGE_SIZE);
  const pageCount = Math.max(1, Math.ceil(items.length / PAGE_SIZE));
  const current = Math.min(page, pageCount - 1);
  const visible = items.slice(current * PAGE_SIZE, (current + 1) * PAGE_SIZE);

  useEffect(() => {
    if (activePage >= 0) setPage(activePage);
  }, [activeId, activePage, filter]);

  useEffect(() => {
    list.current?.scrollTo({ top: 0 });
  }, [current, filter]);

  useEffect(() => {
    if (current !== activePage || !list.current) return;
    const scroller = list.current;
    const active = scroller.querySelector('[aria-current="true"]');
    if (!active) return;
    const bounds = scroller.getBoundingClientRect();
    const card = active.getBoundingClientRect();
    if (card.top < bounds.top) scroller.scrollTop += card.top - bounds.top;
    else if (card.bottom > bounds.bottom) scroller.scrollTop += card.bottom - bounds.bottom;
  }, [activeId, activePage, current]);

  return (
    <section className="ocr-queue" aria-label={t("图片队列")}>
      <div className="ocr-queue-header">
        <strong>{t("图片队列")}</strong>
        <span className="dim">{t("待确认 {n} 张", { n: pending })}</span>
        <Segmented
          value={filter}
          disabled={busy}
          onChange={onFilter}
          options={[
            { value: "pending", label: t("待确认") },
            { value: "difficult", label: t("难例") },
            { value: "all", label: t("全部") },
          ]}
          aria-label={t("筛选图片队列")}
        />
        <div className="ocr-queue-pages" aria-label={t("队列分页")}>
          <Button size="small" disabled={busy || current === 0} onClick={() => setPage(current - 1)} aria-label={t("上一页")}>‹</Button>
          <span>{current + 1} / {pageCount}</span>
          <Button size="small" disabled={busy || current + 1 >= pageCount} onClick={() => setPage(current + 1)} aria-label={t("下一页")}>›</Button>
        </div>
      </div>
      <div className="ocr-queue-scroll" ref={list}>
        {visible.length === 0 ? <Empty image={Empty.PRESENTED_IMAGE_SIMPLE} description={t("当前筛选下没有图片")} /> : (
          <div className="ocr-queue-grid">
            {visible.map((item) => {
              const status = item.status === "todo"
                ? item.regions ? t("待确认") : t("未预标注")
                : item.status === "skipped" ? t("已跳过") : t("已确认");
              const text = item.text || (item.regions ? t("空白") : "—");
              return (
                <button
                  key={item.id}
                  type="button"
                  className="ocr-queue-item"
                  data-status={item.status}
                  aria-current={item.id === activeId ? "true" : undefined}
                  aria-label={`${item.name} · ${text} · ${status}${item.difficult ? ` · ${t("难例")}` : ""}`}
                  title={item.name}
                  disabled={busy}
                  onClick={() => onSelect(item.id)}
                >
                  <img src={thumbUrl(projectPath, item.id)} alt="" loading="lazy" draggable={false} />
                  <span className="ocr-queue-text">{text}{item.regions > 1 && ` +${item.regions - 1}`}</span>
                  <span className="ocr-queue-status">
                    <span className="dim">{status}</span>
                    {item.difficult && <span className="ocr-queue-difficult">{t("难例")}</span>}
                  </span>
                </button>
              );
            })}
          </div>
        )}
      </div>
    </section>
  );
}
