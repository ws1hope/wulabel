import { Select } from "antd";
import type { ImportBatch } from "../api";
import { t } from "../i18n";

export function projectBatchName(batch: ImportBatch) {
  return batch.name || (batch.batch === 0 ? t("历史图片") : t("第 {n} 批", { n: batch.batch }));
}

export default function ProjectBatchSelect({ batches, value, onChange, disabled, compact = false }: {
  batches: ImportBatch[];
  value: number | null;
  onChange: (batch: number | null) => void;
  disabled?: boolean;
  compact?: boolean;
}) {
  return (
    <Select<number | "all">
      aria-label={t("子项目")}
      size={compact ? "small" : "middle"}
      style={{ width: compact ? 166 : 220, maxWidth: "100%", flexShrink: 0 }}
      showSearch
      optionFilterProp="label"
      disabled={disabled}
      value={value ?? "all"}
      onChange={(next) => onChange(next === "all" ? null : next)}
      options={[
        { value: "all", label: t("全部子项目") },
        ...batches.map((batch) => ({
          value: batch.batch,
          label: t("{name} · {n} 张", { name: projectBatchName(batch), n: batch.count }),
          title: batch.createdAt > 0 ? new Date(batch.createdAt * 1000).toLocaleString() : undefined,
        })),
      ]}
    />
  );
}
