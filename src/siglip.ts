import {
  AutoTokenizer,
  SiglipTextModel,
  type PreTrainedTokenizer,
  type PreTrainedModel,
} from '@huggingface/transformers';

// SigLIP2 (多言語 / Gemmaトークナイザ) の ONNX 版。日本語クエリに対応。
export const MODEL_REPO = 'onnx-community/siglip2-base-patch16-224-ONNX';

// SigLIP/SigLIP2 は学習時に系列長 64 で padding される
const MAX_LENGTH = 64;

export type MetaItem = { name: string; url: string };
export type Metadata = { model: string; dim: number; count: number; items: MetaItem[] };
export type Index = { dim: number; matrix: Float32Array; items: MetaItem[] };
export type SearchResult = MetaItem & { score: number };

/* ------------------------------------------------------------------ */
/* 検索インデックスの読み込み（バイナリ埋め込み + メタデータ）            */
/* ------------------------------------------------------------------ */
export async function loadIndex(): Promise<Index> {
  const [metaRes, binRes] = await Promise.all([
    fetch('/metadata.json'),
    fetch('/embeddings.bin'),
  ]);
  if (!metaRes.ok)
    throw new Error(
      `metadata.json を読み込めません (${metaRes.status})。npm run build-index を実行しましたか？`,
    );
  if (!binRes.ok) throw new Error(`embeddings.bin を読み込めません (${binRes.status})。`);

  const meta = (await metaRes.json()) as Metadata;
  const matrix = new Float32Array(await binRes.arrayBuffer());
  if (matrix.length !== meta.count * meta.dim) {
    console.warn(
      `metadata(count=${meta.count}×dim=${meta.dim}) と embeddings.bin(${matrix.length}) が不一致。再ビルドを推奨します。`,
    );
  }
  return { dim: meta.dim, matrix, items: meta.items };
}

/* ------------------------------------------------------------------ */
/* テキストエンコーダ（ブラウザ内で SigLIP2 text タワーを実行）          */
/* ------------------------------------------------------------------ */
let tokenizer: PreTrainedTokenizer | null = null;
let textModel: PreTrainedModel | null = null;
let initPromise: Promise<void> | null = null;

export function initTextEncoder(onProgress?: (p: unknown) => void): Promise<void> {
  if (!initPromise) {
    initPromise = (async () => {
      tokenizer = await AutoTokenizer.from_pretrained(MODEL_REPO);
      textModel = await SiglipTextModel.from_pretrained(MODEL_REPO, {
        // 'q8' = 量子化(約283MB, 高速)。精度重視なら 'fp16'(約565MB)。
        dtype: 'q8',
        // WebGPU対応環境なら 'webgpu' で高速化可。非対応だと失敗するため既定は 'wasm'。
        device: 'wasm',
        progress_callback: onProgress,
      });
    })().catch((e) => {
      initPromise = null; // 失敗時は次回リトライ可能に
      throw e;
    });
  }
  return initPromise;
}

/** 日本語などのテキストを正規化済みの埋め込みベクトル(Float32Array)へ変換 */
export async function encodeText(text: string): Promise<Float32Array> {
  if (!tokenizer || !textModel) {
    throw new Error('モデルが未初期化です。initTextEncoder() を先に呼んでください。');
  }
  const inputs = tokenizer(text, {
    padding: 'max_length',
    max_length: MAX_LENGTH,
    truncation: true,
  });
  const outputs = (await textModel(inputs)) as Record<string, { data: Float32Array }>;
  const pooled = outputs.pooler_output ?? outputs.text_embeds ?? outputs.last_hidden_state;
  if (!pooled) throw new Error('テキスト埋め込みを取得できませんでした。');

  const data = pooled.data;
  let norm = 0;
  for (let i = 0; i < data.length; i++) norm += data[i] * data[i];
  norm = Math.sqrt(norm) || 1;
  const out = new Float32Array(data.length);
  for (let i = 0; i < data.length; i++) out[i] = data[i] / norm;
  return out;
}

/* ------------------------------------------------------------------ */
/* 検索: クエリ埋め込みと全画像埋め込みのコサイン類似度で上位を返す       */
/* （行列は行優先 Float32Array。埋め込みは構築時に L2 正規化済み）        */
/* ------------------------------------------------------------------ */
export function search(query: Float32Array, index: Index, topK = 48): SearchResult[] {
  const { matrix, dim, items } = index;
  const n = items.length;
  const scored = new Array<{ i: number; score: number }>(n);
  for (let i = 0; i < n; i++) {
    const off = i * dim;
    let dot = 0;
    for (let j = 0; j < dim; j++) dot += matrix[off + j] * query[j];
    scored[i] = { i, score: dot };
  }
  scored.sort((a, b) => b.score - a.score);
  return scored.slice(0, topK).map(({ i, score }) => ({ ...items[i], score }));
}
