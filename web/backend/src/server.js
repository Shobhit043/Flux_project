import { createApp } from "./app.js";
import { loadConfig } from "./config.js";

const config = loadConfig();
const app = createApp({ config });

app.listen(config.port, config.host, () => {
  console.log(
    JSON.stringify({
      timestamp: new Date().toISOString(),
      service: "genfillx-web-backend",
      message: `Listening on http://${config.host}:${config.port}`,
      mlApiUrl: config.mlApiUrl,
    })
  );
});
