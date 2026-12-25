// Node-RED settings for the edge box: the defaults, plus a context store on
// disk so the flow's backlog of unsent rows survives a restart of Node-RED.
module.exports = {
  uiPort: process.env.PORT || 1880,
  flowFile: "flows.json",
  credentialSecret: false,
  contextStorage: {
    default: { module: "localfilesystem" },
  },
  logging: { console: { level: "info", metrics: false, audit: false } },
};
