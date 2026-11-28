import "./globals.css";
import type { Metadata } from "next";

export const metadata: Metadata = {
  title: "MOSAIC-GNN Live Demo",
  description:
    "Run the trained pan-cancer multi-omic graph neural network on real " +
    "held-out TCGA patients, in the browser.",
};

export default function RootLayout({
  children,
}: {
  children: React.ReactNode;
}) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}
