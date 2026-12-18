import { useEffect, useState } from "react";
import { api, errText, type TextRegion } from "../api";
import { t } from "../i18n";

type Preview = {
  imageId: number;
  points: TextRegion["points"];
} & ({ url: string } | { error: string });

export default function OcrCropPreview({ imageId, points, index }: {
  imageId: number;
  points: TextRegion["points"];
  index: number;
}) {
  const [preview, setPreview] = useState<Preview | null>(null);

  useEffect(() => {
    let active = true;
    let url: string | undefined;
    api.ocrCropPreview(imageId, points).then((data) => {
      if (!active) return;
      url = URL.createObjectURL(new Blob([data], { type: "image/png" }));
      setPreview({ imageId, points, url });
    }).catch((error) => {
      if (active) setPreview({ imageId, points, error: errText(error) });
    });
    return () => {
      active = false;
      if (url) URL.revokeObjectURL(url);
    };
  }, [imageId, points]);

  const current = preview?.imageId === imageId && preview.points === points ? preview : null;
  return (
    <div className="ocr-region-crop" aria-busy={!current}>
      {current && "url" in current
        ? <img src={current.url} alt={t("第 {n} 个框的 OCR 裁剪图", { n: index + 1 })} />
        : <span className="dim">{current?.error ?? t("正在生成裁剪图…")}</span>}
    </div>
  );
}
