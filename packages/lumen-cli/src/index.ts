import { mkdtemp, readFile, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";

import { checkArgs, previewArgs, renderArgs } from "./args.js";
import { resolveBinary } from "./binary.js";
import type {
  CheckOptions,
  CheckReport,
  CommandOptions,
  CompositionSource,
  OutputResult,
  PreviewOptions,
  RenderOptions,
} from "./options.js";
import { run, runFailed } from "./run.js";

export { LumenCliError } from "./run.js";
export type {
  CheckOptions,
  CheckReport,
  CommandOptions,
  CompositionSource,
  Diagnostic,
  FrameRange,
  OutputResult,
  PreviewOptions,
  QualityPreset,
  RenderConfig,
  RenderOptions,
} from "./options.js";

/** Runs `lumen` with the arguments `args` gives for a report file, and reads what it wrote. */
async function write(
  composition: CompositionSource,
  options: CommandOptions & { readonly output: string },
  args: (report: string) => string[],
): Promise<OutputResult> {
  const binary = resolveBinary();
  const directory = await mkdtemp(join(tmpdir(), "lumen-"));
  try {
    const file = join(directory, "report.json");
    const result = await run(binary, args(file), JSON.stringify(composition), options);
    // A run that failed without a code leaves no report.
    const report = parseReport(await readFile(file, "utf8").catch(() => ""));
    if (result.exitCode !== 0) {
      throw runFailed(result, report?.diagnostics ?? []);
    }
    if (!report) {
      throw new Error("lumen wrote something other than a report");
    }
    const { diagnostics } = report;
    return { output: options.output, files: writtenFiles(result.stdout), diagnostics };
  } finally {
    await rm(directory, { recursive: true, force: true });
  }
}

/** Renders `composition` with the `lumen` binary, like `lumen render - -o <output>`. */
export async function render(
  composition: CompositionSource,
  options: RenderOptions,
): Promise<OutputResult> {
  return write(composition, options, (report) => renderArgs(options, report));
}

/** Writes a contact sheet of `composition`, like `lumen preview - -o <output>`. */
export async function preview(
  composition: CompositionSource,
  options: PreviewOptions,
): Promise<OutputResult> {
  return write(composition, options, (report) => previewArgs(options, report));
}

const WRITTEN = "output written to ";

/** The paths of the `output written to <path>` lines `lumen` prints, one per file it wrote. */
function writtenFiles(stdout: string): string[] {
  return stdout
    .split(/\r?\n/)
    .filter((line) => line.startsWith(WRITTEN))
    .map((line) => line.slice(WRITTEN.length));
}

/**
 * Checks `composition` without rendering it, like `lumen check -`. Resolves with the report
 * whether or not the composition has errors.
 */
export async function check(
  composition: CompositionSource,
  options: CheckOptions = {},
): Promise<CheckReport> {
  const result = await run(resolveBinary(), checkArgs(options), JSON.stringify(composition), {
    ...options,
    captureStdout: true,
  });
  if (result.exitCode === 0 || result.exitCode === 1) {
    const report = parseReport(result.stdout);
    if (report) {
      return report;
    }
  }
  if (result.exitCode !== 0) {
    throw runFailed(result, []);
  }
  throw new Error(`lumen check printed something other than a report: ${result.stdout}`);
}

function parseReport(stdout: string): CheckReport | undefined {
  try {
    const report: unknown = JSON.parse(stdout);
    if (
      typeof report === "object" &&
      report !== null &&
      "ok" in report &&
      typeof report.ok === "boolean" &&
      "diagnostics" in report &&
      Array.isArray(report.diagnostics)
    ) {
      return { ok: report.ok, diagnostics: report.diagnostics };
    }
  } catch {
    // Not JSON, so not a report.
  }
  return undefined;
}
