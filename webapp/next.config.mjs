/** @type {import('next').NextConfig} */
const nextConfig = {
  // The model artefacts are plain binary files under public/; nothing here
  // runs on the server, so the whole site exports as static files and can be
  // hosted anywhere, Vercel included.
  output: "export",
  images: { unoptimized: true },
};
export default nextConfig;
