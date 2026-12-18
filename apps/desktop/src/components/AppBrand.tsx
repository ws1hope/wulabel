import type { ReactNode } from "react";
import logoUrl from "../../src-tauri/icons/app-icon.svg";

export function AppBrand({ collaboration }: { collaboration?: ReactNode }) {
  return (
    <div className="logo">
      <img className="logo-mark" src={logoUrl} alt="" width={27} height={27} />
      <span>咪哆标注</span>
      {collaboration && <span className="logo-context dim">{collaboration}</span>}
    </div>
  );
}
