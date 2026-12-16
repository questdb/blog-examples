FROM nodered/node-red:4.1.18-22
RUN npm install --no-audit --no-fund node-red-contrib-modbus@5.62.1
COPY flows.json settings.js /data/
