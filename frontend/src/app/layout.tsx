import "./globals.css";
import type { ReactNode } from "react";

import { AppNav } from "../components/AppNav";

export const metadata = {
  title: "Document Intelligence",
  description: "Agentic RAG workspace, approvals, and runs"
};

export default function RootLayout({ children }: { children: ReactNode }) {
  return (
    <html lang="en">
      <body className="min-h-screen bg-slate-950 text-slate-100 antialiased">
        <AppNav />
        {children}
      </body>
    </html>
  );
}
