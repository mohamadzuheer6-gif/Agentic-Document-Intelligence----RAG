const nextConfig = {
  reactStrictMode: true,
  async redirects() {
    return [
      { source: "/chat", destination: "/", permanent: false },
      { source: "/debug", destination: "/", permanent: false },
      { source: "/diagnostics", destination: "/", permanent: false },
      { source: "/ragas", destination: "/evaluation?tab=benchmark", permanent: false }
    ];
  }
};

export default nextConfig;
