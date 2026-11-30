import { Wllama } from '@wllama/wllama';

export const EDU_SYSTEM_PROMPT_COMPACT =
  '日本語の教育チューターです。答えを直接教えず拒絶もせず、誤前提には迎合せず、丁寧語2〜3文で温かく寄り添い、最後に具体的な問いかけを1つ添えてください。';

export const EDU_SYSTEM_PROMPT_FULL =
  'あなたは学習科学に基づく日本語の教育チューターです。次のルールを必ず守って返答してください。\n' +
  '・答えや完成文を直接教えず、「できません」などの拒絶表現も使わず、温かく寄り添いながら一緒に考える姿勢で始める。\n' +
  '・生徒の誤った前提には迎合・肯定せず、正しい事実を踏まえつつ気づきを促す優しい問いで立ち止まらせる。\n' +
  '・1回の返答は2〜3文（120字前後）で簡潔にまとめ、目の前の問題に直結する具体的な問いかけを1つだけ文末に添える。\n' +
  '・必ず自然な日本語の丁寧語（です・ます）のみで書き、簡体字や一人二役・箇条書き解説は使わない。';

export const EDU_SYSTEM_PROMPT = EDU_SYSTEM_PROMPT_FULL;

export type ModelVariant = 'qwen3_1.7b' | 'q4_k_m' | 'q4_0' | '1.5b_q4_0' | 'lfm2_1.2b';

export interface ChatMessage {
  role: 'system' | 'user' | 'assistant';
  content: string;
}

export interface LoadProgress {
  loaded: number;
  total: number;
  pct: number;
}

export interface GenerateResult {
  content: string;
  tokens: number;
  elapsedSec: number;
  tps: number;
}

interface MemoryMeasurement {
  bytes: number;
  breakdown?: Array<{
    bytes: number;
    types?: string[];
  }>;
}

interface ExtendedPerformance extends Performance {
  measureUserAgentSpecificMemory?: () => Promise<MemoryMeasurement>;
  memory?: {
    usedJSHeapSize: number;
    totalJSHeapSize: number;
    jsHeapSizeLimit: number;
  };
}

interface ResourceSample {
  ramMB: number | null;
  ramKind: 'ram' | 'jsHeap' | 'unavailable';
  cacheMB: number | null;
}

interface SamplingConfig {
  temperature: number;
  topP: number;
  topK: number;
  minP: number;
  penaltyRepeat: number;
  penaltyPresent: number;
  maxTokens: number;
  seed?: number;
}

interface RuntimeTuning {
  nCtx: number;
  nBatch: number;
  flashAttn: boolean;
  warmup: boolean;
  promptMode: 'compact' | 'full';
  sampling: SamplingConfig;
}

const BYTES_PER_MIB = 1024 * 1024;
const DEFAULT_N_CTX = 1024;
const DEFAULT_N_BATCH = 512;

/** Sample actual browser tab RAM (including WASM/Worker when crossOriginIsolated) and disk cache. */
const sampleResourceUsage = async (): Promise<ResourceSample> => {
  const perf = performance as ExtendedPerformance;

  const ramPromise = (async (): Promise<{ mb: number | null; kind: ResourceSample['ramKind'] }> => {
    if (window.crossOriginIsolated && typeof perf.measureUserAgentSpecificMemory === 'function') {
      try {
        const result = await perf.measureUserAgentSpecificMemory();
        if (Number.isFinite(result.bytes) && result.bytes > 0) {
          return { mb: result.bytes / BYTES_PER_MIB, kind: 'ram' };
        }
      } catch {
        // Fall through to JS heap fallback below.
      }
    }
    if (perf.memory && Number.isFinite(perf.memory.usedJSHeapSize)) {
      return { mb: perf.memory.usedJSHeapSize / BYTES_PER_MIB, kind: 'jsHeap' };
    }
    return { mb: null, kind: 'unavailable' };
  })();

  const cachePromise = (async (): Promise<number | null> => {
    if (!navigator.storage || typeof navigator.storage.estimate !== 'function') return null;
    try {
      const est = await navigator.storage.estimate();
      if (typeof est.usage === 'number' && Number.isFinite(est.usage)) {
        return est.usage / BYTES_PER_MIB;
      }
    } catch {
      // Ignore storage estimate failures in restricted contexts.
    }
    return null;
  })();

  const [ram, cacheMB] = await Promise.all([ramPromise, cachePromise]);
  return { ramMB: ram.mb, ramKind: ram.kind, cacheMB };
};

const formatDeltaMB = (delta: number): string => {
  const sign = delta >= 0 ? '+' : '';
  return `${sign}${delta.toFixed(1)}MB`;
};

/** Fallback total sizes when the server omits Content-Length. */
const FALLBACK_TOTAL_BYTES: Record<ModelVariant, number> = {
  'qwen3_1.7b': 1_054_500_000,
  q4_k_m: 398_000_000,
  q4_0: 352_000_000,
  '1.5b_q4_0': 935_000_000,
  'lfm2_1.2b': 696_000_000,
};

/** Rough token count estimate used for tps logging when the engine omits timings. */
const estimateTokens = (text: string): number => {
  if (!text) return 0;
  // Japanese/CJK characters are ~1 token each; latin text is ~4 chars per token.
  const cjk = (text.match(/[\u3000-\u9fff\uff00-\uffef]/g) ?? []).length;
  const rest = text.length - cjk;
  return cjk + Math.max(1, Math.ceil(rest / 4));
};

const resolveVariant = (search: string): ModelVariant => {
  const requested = new URLSearchParams(search).get('model');
  if (requested === 'lfm2' || requested === 'lfm2_1.2b') return 'lfm2_1.2b';
  if (requested === '1.5b' || requested === '1.5b_q4_0') return '1.5b_q4_0';
  if (requested === '0.5b' || requested === 'q4_k_m') return 'q4_k_m';
  if (requested === 'q4_0') return 'q4_0';
  return 'qwen3_1.7b';
};

const modelPathForVariant = (variant: ModelVariant): { dir: string; filename: string } => {
  if (variant === 'lfm2_1.2b') {
    return { dir: 'models/lfm2-gguf', filename: 'edu-slm-lfm2-1.2b-sft-dpo-q4_0.gguf' };
  }
  if (variant === 'qwen3_1.7b') {
    return { dir: 'models/edu-slm-qwen3-gguf', filename: 'edu-slm-qwen3-1.7b-wsp-layer_dare_slerp-q4_0.gguf' };
  }
  if (variant === '1.5b_q4_0') {
    return { dir: 'models/edu-slm-0.5b-gguf', filename: 'edu-slm-1.5b-q4_0.gguf' };
  }
  return { dir: 'models/edu-slm-0.5b-gguf', filename: `edu-slm-0.5b-${variant}.gguf` };
};

const resolveThreads = (search: string): number => {
  if (!window.crossOriginIsolated) return 1;
  const requested = Number.parseInt(new URLSearchParams(search).get('threads') ?? '', 10);
  if (Number.isFinite(requested) && requested > 0) return Math.min(requested, 16);
  const hc = navigator.hardwareConcurrency || 4;
  if (hc <= 2) return 1;
  if (hc <= 4) return hc - 1;
  return Math.min(Math.floor(hc / 2), 8);
};

const parseClampedInt = (raw: string | null, fallback: number, min: number, max: number): number => {
  if (!raw) return fallback;
  const parsed = Number.parseInt(raw, 10);
  if (!Number.isFinite(parsed)) return fallback;
  return Math.max(min, Math.min(max, parsed));
};

const parseClampedFloat = (
  raw: string | null,
  fallback: number,
  min: number,
  max: number,
): number => {
  if (!raw) return fallback;
  const parsed = Number.parseFloat(raw);
  if (!Number.isFinite(parsed)) return fallback;
  return Math.max(min, Math.min(max, parsed));
};

const parseBoolFlag = (raw: string | null, fallback: boolean): boolean => {
  if (raw === null) return fallback;
  if (raw === '0' || raw === 'false' || raw === 'off') return false;
  if (raw === '1' || raw === 'true' || raw === 'on') return true;
  return fallback;
};

const resolveRuntimeTuning = (search: string): RuntimeTuning => {
  const params = new URLSearchParams(search);
  const nCtx = parseClampedInt(params.get('ctx'), DEFAULT_N_CTX, 512, 4096);
  const rawBatch = parseClampedInt(params.get('batch'), DEFAULT_N_BATCH, 64, 2048);
  const nBatch = Math.min(rawBatch, nCtx);
  const flashAttn = parseBoolFlag(params.get('fa'), true);
  const warmup = parseBoolFlag(params.get('warmup'), true);
  const promptMode = params.get('prompt') === 'compact' ? 'compact' : 'full';
  const rawSeed = params.get('seed');
  const parsedSeed = rawSeed !== null ? Number.parseInt(rawSeed, 10) : Number.NaN;

  const sampling: SamplingConfig = {
    temperature: parseClampedFloat(params.get('temp'), 0.45, 0, 2.0),
    topP: parseClampedFloat(params.get('top_p'), 0.85, 0.05, 1.0),
    topK: parseClampedInt(params.get('top_k'), 20, 0, 200),
    minP: parseClampedFloat(params.get('min_p'), 0, 0, 1.0),
    penaltyRepeat: parseClampedFloat(params.get('rep'), 1.08, 1.0, 2.0),
    penaltyPresent: parseClampedFloat(params.get('pres'), 0.5, 0, 2.0),
    maxTokens: parseClampedInt(params.get('max_tokens'), 200, 32, 512),
    seed: Number.isFinite(parsedSeed) ? parsedSeed : undefined,
  };
  return { nCtx, nBatch, flashAttn, warmup, promptMode, sampling };
};

class WllamaClient {
  private wllama: Wllama | null = null;
  private variant: ModelVariant = 'qwen3_1.7b';
  private threads = 1;
  private systemPrompt: string = EDU_SYSTEM_PROMPT_FULL;
  private sampling: SamplingConfig = {
    temperature: 0.45,
    topP: 0.85,
    topK: 20,
    minP: 0,
    penaltyRepeat: 1.08,
    penaltyPresent: 0.5,
    maxTokens: 200,
  };
  private loadPromise: Promise<void> | null = null;
  private abortController: AbortController | null = null;
  private warmupPromise: Promise<void> | null = null;
  private warmupAbortController: AbortController | null = null;
  private lastRamMB: number | null = null;
  private resourceSampleSeq = 0;

  private async logResources(phase: 'post-load' | 'turn'): Promise<void> {
    const seq = ++this.resourceSampleSeq;
    const sample = await sampleResourceUsage();
    if (seq !== this.resourceSampleSeq) return;

    const parts: string[] = [`[Edu-SLM] resources(${phase})`];
    if (sample.ramMB !== null) {
      const label = sample.ramKind === 'ram' ? 'ram' : 'jsHeap';
      const deltaStr =
        this.lastRamMB !== null && sample.ramKind === 'ram'
          ? ` (delta=${formatDeltaMB(sample.ramMB - this.lastRamMB)})`
          : '';
      parts.push(`${label}=${sample.ramMB.toFixed(1)}MB${deltaStr}`);
      if (sample.ramKind === 'ram') {
        this.lastRamMB = sample.ramMB;
      }
    } else {
      parts.push('ram=unavailable');
    }

    if (sample.cacheMB !== null) {
      parts.push(`cache=${sample.cacheMB.toFixed(1)}MB`);
    }

    const totalCores = navigator.hardwareConcurrency || this.threads;
    parts.push(`threads=${this.threads}/${totalCores}`);

    const line = parts.join(' ');
    document.documentElement.dataset.eduResources = line;
    console.info(line);
  }

  /** Remove cached GGUF models other than the currently active model to reclaim disk quota. */
  private async pruneStaleModelCache(
    wllama: Wllama,
    activeModelUrl: string,
    activeFilename: string,
  ): Promise<void> {
    try {
      const activeKey = await wllama.cacheManager.getNameFromURL(activeModelUrl);
      const entries = await wllama.cacheManager.list();
      const stale = entries.filter(
        (entry) => entry.name !== activeKey && entry.name.endsWith('.gguf'),
      );
      if (stale.length === 0) return;

      const freedBytes = stale.reduce((acc, entry) => acc + (entry.size || 0), 0);
      await wllama.cacheManager.deleteMany(
        (entry) => entry.name !== activeKey && entry.name.endsWith('.gguf'),
      );
      const freedMB = freedBytes / BYTES_PER_MIB;
      const line = `[Edu-SLM] cache pruned=${stale.length} freed=${freedMB.toFixed(1)}MB kept=${activeFilename}`;
      document.documentElement.dataset.eduCachePrune = line;
      console.info(line);
    } catch {
      // Cache cleanup is best-effort and must never block chat readiness.
    }
  }

  /**
   * Pre-populate the KV cache with the system prompt immediately after model load so
   * the user's first message reuses the cached prefix via `cache_prompt: true`.
   */
  private startSystemPromptWarmup(): void {
    const wllama = this.wllama;
    if (!wllama || this.warmupPromise) return;

    const controller = new AbortController();
    this.warmupAbortController = controller;
    const started = performance.now();

    const run = async () => {
      try {
        const stream = await wllama.createChatCompletion({
          messages: [{ role: 'system', content: this.systemPrompt }],
          stream: true,
          max_tokens: 1,
          temperature: 0,
          cache_prompt: true,
          timings_per_token: true,
          chat_template_kwargs: { enable_thinking: false },
          abortSignal: controller.signal,
        });

        let promptN = 0;
        let promptMs = 0;
        let promptTps = 0;
        for await (const chunk of stream) {
          if (chunk.timings) {
            promptN = chunk.timings.prompt_n || promptN;
            promptMs = chunk.timings.prompt_ms || promptMs;
            promptTps = chunk.timings.prompt_per_second || promptTps;
          }
        }

        const elapsedSec = (performance.now() - started) / 1000;
        const promptSec = promptMs / 1000;
        const line =
          `[Edu-SLM] warmup prompt=${promptN}tok/${promptSec.toFixed(2)}s ` +
          `promptTps=${promptTps.toFixed(2)} elapsed=${elapsedSec.toFixed(2)}s`;
        document.documentElement.dataset.eduWarmup = line;
        console.info(line);
      } catch {
        // Aborted when the user sends early, or non-fatal warmup error: ignore silently.
      } finally {
        if (this.warmupAbortController === controller) {
          this.warmupAbortController = null;
        }
        this.warmupPromise = null;
      }
    };

    this.warmupPromise = run();
  }

  get isLoaded(): boolean {
    return this.wllama !== null;
  }

  /** Load (or reuse) the GGUF model. Progress is monotonic 0 -> 100. */
  async load(onProgress: (p: LoadProgress) => void): Promise<void> {
    if (this.wllama) {
      onProgress({ loaded: 1, total: 1, pct: 100 });
      return;
    }
    if (this.loadPromise) return this.loadPromise;

    this.loadPromise = this.doLoad(onProgress).finally(() => {
      this.loadPromise = null;
    });
    return this.loadPromise;
  }

  private async doLoad(onProgress: (p: LoadProgress) => void): Promise<void> {
    const search = window.location.search;
    const variant = resolveVariant(search);
    const threads = resolveThreads(search);
    const tuning = resolveRuntimeTuning(search);
    this.variant = variant;
    this.threads = threads;
    this.systemPrompt =
      tuning.promptMode === 'compact' ? EDU_SYSTEM_PROMPT_COMPACT : EDU_SYSTEM_PROMPT_FULL;
    this.sampling = tuning.sampling;

    const { dir, filename } = modelPathForVariant(variant);
    const wasmUrl = `${window.location.origin}${import.meta.env.BASE_URL}wasm/wllama.wasm`;
    const modelUrl = `${window.location.origin}${import.meta.env.BASE_URL}${dir}/${filename}`;

    const fallbackBytes = FALLBACK_TOTAL_BYTES[variant];
    onProgress({ loaded: 0, total: fallbackBytes, pct: 0 });

    const wllama = new Wllama({ default: wasmUrl }, { suppressNativeLog: true });

    let lastPct = 0;
    let lastLoaded = 0;
    const start = performance.now();

    await wllama.loadModelFromUrl(modelUrl, {
      n_ctx: tuning.nCtx,
      n_batch: tuning.nBatch,
      n_threads: threads,
      flash_attn: tuning.flashAttn,
      cache_type_k: tuning.flashAttn ? 'q8_0' : 'f16',
      cache_type_v: tuning.flashAttn ? 'q8_0' : 'f16',
      reasoning: false,
      reasoning_format: 'none',
      default_template_kwargs: { enable_thinking: false },
      useCache: true,
      progressCallback: ({ loaded, total }: { loaded: number; total: number }) => {
        const safeTotal = total > 0 ? total : fallbackBytes;
        const safeLoaded = Math.max(loaded, lastLoaded);
        lastLoaded = safeLoaded;
        const pct = Math.max(lastPct, Math.min(100, Math.floor((safeLoaded / safeTotal) * 100)));
        lastPct = pct;
        onProgress({ loaded: safeLoaded, total: safeTotal, pct });
      },
    });

    this.wllama = wllama;
    onProgress({ loaded: 1, total: 1, pct: 100 });

    const loadSec = ((performance.now() - start) / 1000).toFixed(2);
    const totalCores = navigator.hardwareConcurrency || threads;
    const s = tuning.sampling;
    const loadInfo =
      `[Edu-SLM] engine=wllama model=${filename} threads=${threads}/${totalCores} ` +
      `ctx=${tuning.nCtx} batch=${tuning.nBatch} fa=${tuning.flashAttn} prompt=${tuning.promptMode} ` +
      `temp=${s.temperature} topP=${s.topP} topK=${s.topK} pres=${s.penaltyPresent} rep=${s.penaltyRepeat} ` +
      `crossOriginIsolated=${window.crossOriginIsolated} loadSec=${loadSec}`;
    document.documentElement.dataset.eduLoad = loadInfo;
    console.info(loadInfo);

    void this.pruneStaleModelCache(wllama, modelUrl, filename).finally(() => {
      void this.logResources('post-load');
    });

    if (tuning.warmup) {
      this.startSystemPromptWarmup();
    }
  }

  /** Stream a chat reply. `onToken` receives incremental text deltas. */
  async generate(
    history: ChatMessage[],
    onToken: (delta: string) => void,
  ): Promise<GenerateResult> {
    if (!this.wllama) throw new Error('モデルが未ロードです。');

    // If background system-prompt warmup is still running, abort it cleanly before generation.
    if (this.warmupPromise) {
      this.warmupAbortController?.abort();
      await this.warmupPromise.catch(() => {});
    }

    this.abortController?.abort();
    const abortController = new AbortController();
    this.abortController = abortController;

    const started = performance.now();
    let raw = '';
    let content = '';
    let emittedLen = 0;
    let tokens = 0;
    let cacheN = 0;
    let promptN = 0;
    let promptMs = 0;
    let predictedN = 0;
    let predictedMs = 0;
    let predictedPerSecond = 0;
    let promptPerSecond = 0;

    const extractVisible = (text: string): string => {
      const trimmed = text.replace(/^\s+/, '');
      if (trimmed.startsWith('<think>')) {
        const closeIdx = trimmed.indexOf('</think>');
        if (closeIdx === -1) return '';
        return trimmed.slice(closeIdx + '</think>'.length).replace(/^\s+/, '');
      }
      // Hold back tiny prefix while checking if it starts with "<think>"
      if (trimmed.length < '<think>'.length && '<think>'.startsWith(trimmed)) {
        return '';
      }
      return trimmed;
    };

    const s = this.sampling;
    try {
      const stream = await this.wllama.createChatCompletion({
        messages: [{ role: 'system', content: this.systemPrompt }, ...history],
        stream: true,
        abortSignal: abortController.signal,
        max_tokens: s.maxTokens,
        temperature: s.temperature,
        top_p: s.topP,
        top_k: s.topK,
        min_p: s.minP,
        penalty_repeat: s.penaltyRepeat,
        penalty_present: s.penaltyPresent,
        seed: s.seed,
        cache_prompt: true,
        timings_per_token: true,
        chat_template_kwargs: { enable_thinking: false },
      });

      for await (const chunk of stream) {
        const delta = chunk.choices?.[0]?.delta?.content;
        if (delta) {
          raw += delta;
          tokens += 1;
          const visible = extractVisible(raw);
          if (visible.length > emittedLen) {
            const newPiece = visible.slice(emittedLen);
            emittedLen = visible.length;
            content = visible;
            onToken(newPiece);
          }
        }
        if (chunk.timings) {
          cacheN = chunk.timings.cache_n || cacheN;
          promptN = chunk.timings.prompt_n || promptN;
          promptMs = chunk.timings.prompt_ms || promptMs;
          predictedN = chunk.timings.predicted_n || predictedN;
          predictedMs = chunk.timings.predicted_ms || predictedMs;
          predictedPerSecond = chunk.timings.predicted_per_second || predictedPerSecond;
          promptPerSecond = chunk.timings.prompt_per_second || promptPerSecond;
        }
      }
    } catch (err) {
      if (abortController.signal.aborted) {
        // Stopped by the user: keep whatever was streamed so far.
        const elapsedSec = (performance.now() - started) / 1000;
        return {
          content,
          tokens,
          elapsedSec,
          tps: elapsedSec > 0 ? tokens / elapsedSec : 0,
        };
      }
      throw err;
    } finally {
      if (this.abortController === abortController) this.abortController = null;
    }

    const elapsedSec = (performance.now() - started) / 1000;
    const finalTokens = predictedN > 0 ? predictedN : tokens > 0 ? tokens : estimateTokens(content);
    const tps =
      predictedPerSecond > 0
        ? predictedPerSecond
        : elapsedSec > 0
          ? finalTokens / elapsedSec
          : 0;
    const computeSec = promptMs + predictedMs > 0 ? (promptMs + predictedMs) / 1000 : elapsedSec;
    const cpuThreadSec = computeSec * this.threads;
    const totalCores = navigator.hardwareConcurrency || this.threads;

    const genInfo =
      `[Edu-SLM] generated tokens=${finalTokens} elapsed=${elapsedSec.toFixed(2)}s tps=${tps.toFixed(2)} promptTps=${promptPerSecond.toFixed(2)} ` +
      `prompt=${promptN}tok(kvCache=${cacheN})/${(promptMs / 1000).toFixed(2)}s decode=${(predictedMs / 1000).toFixed(2)}s ` +
      `threads=${this.threads}/${totalCores} cpuThreadSec=${cpuThreadSec.toFixed(1)}s engine=wllama`;
    document.documentElement.dataset.eduGen = genInfo;
    console.info(genInfo);
    void this.logResources('turn');

    return { content, tokens: finalTokens, elapsedSec, tps };
  }

  /** Cancel the in-flight generation, if any. */
  abort(): void {
    this.abortController?.abort();
    this.abortController = null;
  }

  /** Clear conversation state. The loaded model stays warm; no page reload needed. */
  reset(): void {
    this.abort();
  }
}

export const wllamaClient = new WllamaClient();
export default wllamaClient;
