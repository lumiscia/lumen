import { spawn } from "node:child_process";
import process from "node:process";
import type { Readable, Writable } from "node:stream";

import type { Diagnostic } from "@lumiscia/lumen-types";

const STDERR_TAIL_CHARS = 16_384;

/** `lumen` failed: it exited with a non-zero code or by a signal, or it couldn't be started. */
export class LumenCliError extends Error {
  /**
   * Why it failed, where `lumen` gave a code: that of the first error in `diagnostics`, such as
   * `media.not_found`, or `cli.not_installed` or `cli.not_started` when there was no `lumen` to
   * run. Codes you don't know may appear.
   */
  readonly code: string | undefined;
  /**
   * Each error of a composition that didn't load, or the one the run ended with. Empty when it
   * failed without a code.
   */
  readonly diagnostics: readonly Diagnostic[];
  /** The exit code, or `null` when a signal ended the process or it never started. */
  readonly exitCode: number | null;
  /** The signal that ended the process, such as `"SIGTERM"`, or `null` when it exited. */
  readonly signal: string | null;
  /** The end of what `lumen` wrote to stderr. */
  readonly stderr: string;

  constructor(message: string, fields: LumenCliErrorFields = {}) {
    super(message, fields.cause === undefined ? undefined : { cause: fields.cause });
    this.name = "LumenCliError";
    this.diagnostics = fields.diagnostics ?? [];
    this.code = fields.code ?? this.diagnostics.find(({ severity }) => severity === "error")?.code;
    this.exitCode = fields.exitCode ?? null;
    this.signal = fields.signal ?? null;
    this.stderr = fields.stderr ?? "";
  }
}

interface LumenCliErrorFields {
  readonly cause?: unknown;
  readonly code?: string;
  readonly diagnostics?: readonly Diagnostic[];
  readonly exitCode?: number | null;
  readonly signal?: string | null;
  readonly stderr?: string;
}

/** The error for a run that ended with `result`, whose report held `diagnostics`. */
export function runFailed(
  { exitCode, signal, stderr }: RunResult,
  diagnostics: readonly Diagnostic[],
): LumenCliError {
  const how = signal === null ? `exited with code ${exitCode}` : `was stopped by ${signal}`;
  const printed = stderr.trim() === "" ? "" : `:\n${stderr.trim()}`;
  return new LumenCliError(`lumen ${how}${printed}`, { diagnostics, exitCode, signal, stderr });
}

export interface RunOptions {
  /** Keeps stdout for the caller only, instead of also passing it through. */
  readonly captureStdout?: boolean | undefined;
  readonly quiet?: boolean | undefined;
  readonly signal?: AbortSignal | undefined;
}

export interface RunResult {
  readonly exitCode: number | null;
  readonly signal: string | null;
  readonly stdout: string;
  readonly stderr: string;
}

/**
 * Runs `binary` with `input` as its stdin and resolves when it has exited, whatever the status.
 * Rejects when it can't start, or when `options.signal` aborts.
 */
export function run(
  binary: string,
  args: readonly string[],
  input: string,
  options: RunOptions,
): Promise<RunResult> {
  const { captureStdout = false, quiet = false, signal } = options;
  return new Promise((resolve, reject) => {
    if (signal?.aborted) {
      reject(signal.reason);
      return;
    }

    const child = spawn(binary, args, { stdio: "pipe" });
    let stdout = "";
    let stderr = "";

    child.stdout.setEncoding("utf8").on("data", (chunk: string) => {
      stdout += chunk;
    });
    child.stderr.setEncoding("utf8").on("data", (chunk: string) => {
      stderr = (stderr + chunk).slice(-STDERR_TAIL_CHARS);
      // The cut can fall inside a surrogate pair.
      if (/^[\uDC00-\uDFFF]/.test(stderr)) {
        stderr = stderr.slice(1);
      }
    });
    const stopForwarding = [
      ...(quiet || captureStdout ? [] : [forward(child.stdout, process.stdout)]),
      ...(quiet ? [] : [forward(child.stderr, process.stderr)]),
    ];

    // The binary can exit before reading all of its input; its exit status says what happened.
    child.stdin.on("error", () => {});
    child.stdin.end(input);

    const abort = () => {
      child.kill();
    };
    signal?.addEventListener("abort", abort, { once: true });

    const finished = () => {
      signal?.removeEventListener("abort", abort);
      for (const stop of stopForwarding) {
        stop();
      }
    };

    child.on("error", (error) => {
      finished();
      reject(
        new LumenCliError(`could not run ${binary}: ${error.message}`, {
          code: "cli.not_started",
          cause: error,
        }),
      );
    });
    child.on("close", (exitCode, exitSignal) => {
      finished();
      if (signal?.aborted) {
        reject(signal.reason);
      } else {
        resolve({ exitCode, signal: exitSignal, stdout, stderr });
      }
    });
  });
}

/**
 * Writes what `from` reads to `to`, pausing `from` while `to` is full instead of queueing the
 * output for a slow reader. A `to` that fails, such as a closed pipe, is no longer written to,
 * and `from` keeps flowing. Returns a function that stops forwarding.
 */
function forward(from: Readable, to: Writable): () => void {
  let waitingForDrain = false;
  let writing = 0;
  let stopped = false;
  const resume = () => {
    waitingForDrain = false;
    from.resume();
  };
  const stopWriting = () => {
    from.off("data", write);
    to.off("drain", resume);
    resume();
  };
  // A failed write calls back before `to` emits its error, so the listener stays a tick longer.
  const release = () => {
    if (stopped && writing === 0) {
      setImmediate(() => to.off("error", stopWriting));
    }
  };
  const written = () => {
    writing -= 1;
    release();
  };
  function write(chunk: string) {
    writing += 1;
    if (!to.write(chunk, written) && !waitingForDrain) {
      waitingForDrain = true;
      from.pause();
      to.once("drain", resume);
    }
  }
  from.on("data", write);
  to.on("error", stopWriting);
  return () => {
    stopped = true;
    from.off("data", write);
    to.off("drain", resume);
    release();
  };
}
