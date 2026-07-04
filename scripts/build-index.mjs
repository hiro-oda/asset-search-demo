// 2Dアセットの検索インデックスを構築する（Vercel Blob へアップロード + SigLIP2 埋め込み）
//
//   入力 : assets/ 内の画像（.png / .jpg / .webp など）
//   出力 : public/embeddings.bin  … Float32, N×dim, row-major（正規化済み）
//          public/metadata.json   … { model, dim, count, items:[{ name, url }] }
//
//   実行 : npm run build-index      （.env.local の BLOB_READ_WRITE_TOKEN を使用）
//
//   特徴 : 画像1点ごとに .cache/index へ結果を保存するため、
//          途中で失敗しても再実行すれば続きから再開できます（1万点向け）。
import { readdir, readFile, writeFile, mkdir } from 'node:fs/promises';
import { existsSync } from 'node:fs';
import path from 'node:path';
import sharp from 'sharp';
import { put } from '@vercel/blob';
import { AutoProcessor, SiglipVisionModel, RawImage } from '@huggingface/transformers';

const MODEL_REPO = 'onnx-community/siglip2-base-patch16-224-ONNX';
const ASSETS_DIR = path.resolve(process.env.ASSETS_DIR || 'assets');
const CACHE_DIR = path.resolve('.cache/index');
const PUBLIC_DIR = path.resolve('public');
const BLOB_PREFIX = process.env.BLOB_PREFIX || 'siglip2-demo';
const THUMB_MAX = Number(process.env.THUMB_MAX || 512);
const IMG_EXT = /\.(jpe?g|png|webp|gif|bmp|avif|tiff?)$/i;

const token = process.env.BLOB_READ_WRITE_TOKEN;
if (!token) {
  console.error('✗ 環境変数 BLOB_READ_WRITE_TOKEN が未設定です。');
  console.error('  .env.local に  BLOB_READ_WRITE_TOKEN=vercel_blob_rw_xxx  を記載してください。');
  process.exit(1);
}

function l2normalize(arr) {
  let n = 0;
  for (const x of arr) n += x * x;
  n = Math.sqrt(n) || 1;
  return arr.map((x) => x / n);
}
const cachePath = (name) => path.join(CACHE_DIR, name.replace(/[^\w.-]/g, '_') + '.json');

await mkdir(CACHE_DIR, { recursive: true });
await mkdir(PUBLIC_DIR, { recursive: true });

let files;
try {
  files = (await readdir(ASSETS_DIR)).filter((f) => IMG_EXT.test(f)).sort();
} catch {
  console.error(`✗ assets フォルダが見つかりません: ${ASSETS_DIR}`);
  console.error('  画像を assets/ に置くか、npm run fetch-images を実行してください。');
  process.exit(1);
}
if (files.length === 0) {
  console.error(`✗ 画像がありません: ${ASSETS_DIR}`);
  process.exit(1);
}

console.log(`モデルを読み込み中: ${MODEL_REPO}`);
const processor = await AutoProcessor.from_pretrained(MODEL_REPO);
// 一度きりのオフライン処理なので精度優先で fp32（軽くするなら 'q8'）
const vision = await SiglipVisionModel.from_pretrained(MODEL_REPO, { dtype: 'fp32' });

console.log(`${files.length} 点を処理します（アップロード + 埋め込み・再開可能）…\n`);
let done = 0;
let skipped = 0;
let failed = 0;

for (let i = 0; i < files.length; i++) {
  const f = files[i];
  const cp = cachePath(f);
  if (existsSync(cp)) {
    skipped++;
    process.stdout.write(`\r  [${i + 1}/${files.length}] 済:${skipped}                              `);
    continue;
  }
  const src = path.join(ASSETS_DIR, f);
  try {
    // 1) 表示用サムネイル(webp)を生成
    const thumb = await sharp(src)
      .rotate() // EXIF に従って自動回転
      .resize(THUMB_MAX, THUMB_MAX, { fit: 'inside', withoutEnlargement: true })
      .webp({ quality: 82 })
      .toBuffer();

    // 2) Vercel Blob にアップロードして公開URLを取得
    const base = f.replace(/\.[^.]+$/, '');
    const { url } = await put(`${BLOB_PREFIX}/${base}.webp`, thumb, {
      access: 'public',
      token,
      addRandomSuffix: false,
      allowOverwrite: true,
      contentType: 'image/webp',
    });

    // 3) SigLIP2 vision タワーで画像埋め込みを計算
    const img = await RawImage.read(src);
    const out = await vision(await processor(img));
    const pooled = out.pooler_output ?? out.image_embeds;
    if (!pooled) throw new Error('pooler_output を取得できません');
    const embedding = l2normalize(Array.from(pooled.data));

    // 4) 再開用にキャッシュへ保存
    await writeFile(cp, JSON.stringify({ name: f, url, embedding }));
    done++;
    process.stdout.write(`\r  [${i + 1}/${files.length}] ${f.slice(0, 30).padEnd(30)} ✓ 新規:${done} 失敗:${failed}   `);
  } catch (e) {
    failed++;
    console.warn(`\n  ✗ ${f}: ${e.message}`);
  }
}
console.log(`\n\nアップロード/埋め込み完了: 新規 ${done} / 再開 ${skipped} / 失敗 ${failed}`);

// 5) キャッシュを結合して embeddings.bin + metadata.json を書き出し
console.log('インデックスを書き出し中…');
const items = [];
const vectors = [];
for (const f of files) {
  const cp = cachePath(f);
  if (!existsSync(cp)) continue;
  const rec = JSON.parse(await readFile(cp, 'utf8'));
  items.push({ name: rec.name, url: rec.url });
  vectors.push(rec.embedding);
}
if (vectors.length === 0) {
  console.error('✗ 有効なレコードがありません');
  process.exit(1);
}
const dim = vectors[0].length;
const flat = new Float32Array(vectors.length * dim);
for (let i = 0; i < vectors.length; i++) flat.set(vectors[i], i * dim);

await writeFile(path.join(PUBLIC_DIR, 'embeddings.bin'), Buffer.from(flat.buffer));
await writeFile(
  path.join(PUBLIC_DIR, 'metadata.json'),
  JSON.stringify({ model: MODEL_REPO, dim, count: items.length, items }),
);

const mb = (flat.byteLength / 1e6).toFixed(1);
console.log(`\n完了 ✓`);
console.log(`  public/embeddings.bin  (${items.length} × ${dim}, ${mb}MB)`);
console.log(`  public/metadata.json   (${items.length} 件)`);
console.log(`\n次: npm run dev で確認 → git push / vercel --prod でデプロイ`);
