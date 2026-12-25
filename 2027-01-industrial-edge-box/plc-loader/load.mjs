// Compile a Structured Text program with STruC++ and install it on an
// OpenPLC Runtime v4, the way the OpenPLC Editor does, without the editor:
//   1. compile ST to C++ (STruC++ library API, with the debug table the runtime links against)
//   2. pack program.zip in the editor's bundle layout
//   3. create the first user if needed, log in, upload, wait for the build, start the PLC
import { createHash } from "node:crypto";
import { readFileSync, readdirSync, statSync } from "node:fs";
import { basename, dirname, join, relative } from "node:path";
import { createRequire } from "node:module";
import AdmZip from "adm-zip";
import { compile, discoverStlibs } from "strucpp/node";

const RUNTIME = process.env.RUNTIME_URL ?? "https://openplc:8443";
const USER = process.env.PLC_USER ?? "admin";
const PASSWORD = process.env.PLC_PASSWORD ?? "edgebox-demo";
const ST_FILE = process.env.ST_FILE ?? "/plc/tank_control.st";
const CONF_DIR = process.env.CONF_DIR ?? "/plc";

// The runtime serves a self-signed certificate.
process.env.NODE_TLS_REJECT_UNAUTHORIZED = "0";

const require = createRequire(import.meta.url);
const strucppRoot = dirname(require.resolve("strucpp/package.json"));

function buildBundle() {
  const source = readFileSync(ST_FILE, "utf-8");
  const md5 = createHash("md5").update(source).digest("hex");
  const result = compile(source, {
    headerFileName: "generated.hpp",
    fileName: basename(ST_FILE),
    debug: true,
    lineMapping: true,
    libraries: discoverStlibs(join(strucppRoot, "libs")),
    providedHeaders: [],
    md5,
  });
  if (!result.success) {
    console.error("STruC++ compile failed:");
    console.error(JSON.stringify(result.errors, null, 2));
    process.exit(1);
  }

  const zip = new AdmZip();
  const add = (name, content) => zip.addFile(name, Buffer.from(content));
  add("program.st", source);
  if (result.cppFiles?.length) {
    for (const f of result.cppFiles) add(f.name, f.content);
  } else {
    add("generated.cpp", result.cppCode);
  }
  add("generated.hpp", result.headerCode);
  if (result.libraryHeader) add(result.libraryHeader.name, result.libraryHeader.content);
  if (result.debugTableCpp !== undefined) add("generated_debug.cpp", result.debugTableCpp);
  if (result.debugMap !== undefined) add("debug-map.json", JSON.stringify(result.debugMap, null, 2));
  add("defines.h", `#pragma once\n// Program MD5\n#define PROGRAM_MD5 "${md5}"\n`);
  add("c_blocks.h", "// Empty file\n");

  const headers = join(strucppRoot, "src", "runtime", "include");
  const walk = (dir) => {
    for (const entry of readdirSync(dir)) {
      const path = join(dir, entry);
      if (statSync(path).isDirectory()) walk(path);
      else add(`strucpp_runtime/include/${relative(headers, path)}`, readFileSync(path));
    }
  };
  walk(headers);

  // A plugin starts only when its configuration is in the upload.
  add("conf/modbus_master.json", readFileSync(join(CONF_DIR, "modbus_master.json")));
  add("conf/modbus_slave.json", readFileSync(join(CONF_DIR, "modbus_slave.json")));

  console.log(`compiled ${basename(ST_FILE)} (md5 ${md5}, ${result.warnings.length} warnings)`);
  return zip.toBuffer();
}

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

async function api(path, { token, ...init } = {}) {
  const headers = { ...(init.headers ?? {}) };
  if (token) headers.Authorization = `Bearer ${token}`;
  const res = await fetch(`${RUNTIME}/api/${path}`, { ...init, headers });
  const text = await res.text();
  let body;
  try { body = JSON.parse(text); } catch { body = text; }
  return { status: res.status, body };
}

async function waitForRuntime() {
  for (let i = 0; i < 120; i++) {
    try {
      await api("get-users-info");
      return;
    } catch {
      await sleep(1000);
    }
  }
  throw new Error(`runtime at ${RUNTIME} did not come up`);
}

async function login() {
  const json = { "Content-Type": "application/json" };
  // Succeeds once, on a fresh runtime; afterwards the user exists already.
  await api("create-user", {
    method: "POST", headers: json,
    body: JSON.stringify({ username: USER, password: PASSWORD, role: "admin" }),
  });
  const res = await api("login", {
    method: "POST", headers: json,
    body: JSON.stringify({ username: USER, password: PASSWORD }),
  });
  if (res.status !== 200) throw new Error(`login failed: ${res.status} ${JSON.stringify(res.body)}`);
  return res.body.access_token;
}

const bundle = buildBundle();
await waitForRuntime();
const token = await login();

const form = new FormData();
form.append("file", new Blob([bundle], { type: "application/zip" }), "program.zip");
const upload = await api("upload-file", { method: "POST", body: form, token });
console.log("upload:", JSON.stringify(upload.body));

let build;
for (let i = 0; i < 600; i++) {
  build = (await api("compilation-status", { token })).body;
  if (build.status === "SUCCESS" || build.status === "FAILED") break;
  await sleep(1000);
}
console.log(`build: ${build.status}`);
if (build.status !== "SUCCESS") {
  for (const line of build.logs ?? []) console.log("  " + line);
  process.exit(1);
}

console.log("start:", JSON.stringify((await api("start-plc", { token })).body));
for (let i = 0; i < 30; i++) {
  const s = (await api("status", { token })).body;
  // Documented as "RUNNING"; v4.4.1 answers "STATUS:RUNNING".
  if (String(s.status).endsWith("RUNNING")) {
    console.log("PLC is RUNNING");
    process.exit(0);
  }
  await sleep(1000);
}
console.log("status:", JSON.stringify((await api("status", { token })).body));
process.exit(1);
