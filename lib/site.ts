// Next Link applies basePath itself. Raw asset requests need the same prefix.
export const sitePath = (path: string) =>
  (process.env.NEXT_PUBLIC_BASE_PATH || "") + path;
