# FUXA 1.3.6 (build 3126), the first build with the native QuestDB history store.
FROM frangoteam/fuxa@sha256:9f01cdc529f3d2e5ec9db3130bb1f40ef44c3e964acab95c77bc3b13c1875079
WORKDIR /usr/src/app/FUXA/server
# FUXA installs device drivers from npm on first use; install the Modbus one up front.
RUN npm install --prefix _pkg/runtime --no-audit --no-fund modbus-serial@8.0.19
COPY mysettings.json _appdata/mysettings.json
