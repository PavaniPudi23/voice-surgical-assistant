import type { Metadata } from "next";
import "./styles.css";

export const metadata: Metadata = {
  title: "VoxSurge | Pre-operative Assistant",
  description: "A local, voice-enabled assistant for reviewing pre-operative reports.",
};

export default function RootLayout({ children }: Readonly<{ children: React.ReactNode }>) {
  return <html lang="en"><body>{children}</body></html>;
}
