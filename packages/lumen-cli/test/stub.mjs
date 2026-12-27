#!/usr/bin/env node
// Stands in for the lumen binary. STUB_RECORD names the file it writes its arguments and stdin to,
// and STUB_MODE picks what it does after that. It writes a report with one warning where --report
// says, or with one error when it fails.
import { writeFileSync } from "node:fs";

const mode = process.env.STUB_MODE;
const record = process.env.STUB_RECORD;

if (mode === "exit-early") {
  process.stderr.write("rejected early\n");
  process.exit(2);
}

if (mode === "hang") {
  writeFileSync(record, JSON.stringify({ pid: process.pid }));
  setInterval(() => {}, 1000);
} else {
  let stdin = "";
  process.stdin.setEncoding("utf8");
  process.stdin.on("data", (chunk) => (stdin += chunk));
  process.stdin.on("end", () => {
    const args = process.argv.slice(2);
    writeFileSync(record, JSON.stringify({ args, stdin }));
    const report = args.find((arg) => arg.startsWith("--report="));
    if (report) {
      const ok = mode !== "fail";
      const diagnostic = ok
        ? { severity: "warning", code: "font.fallback", path: "", message: "no font" }
        : { severity: "error", code: "media.not_found", path: "", message: "boom" };
      const contents = JSON.stringify({ ok, diagnostics: [diagnostic] });
      writeFileSync(report.slice("--report=".length), contents);
    }
    if (mode === "fail") {
      process.stderr.write("lumen failed: boom\n");
      process.exit(3);
    }
    if (mode === "report") {
      process.stdout.write(process.env.STUB_STDOUT);
      process.exit(Number(process.env.STUB_EXIT));
    }
  });
}
