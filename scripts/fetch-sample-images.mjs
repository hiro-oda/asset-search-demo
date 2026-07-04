// 動作確認用のサンプル画像を Lorem Picsum から assets/ に取得する（任意）。
// 実データ（ゲームの2Dアセット）が用意できたら assets/ に入れ替えてください。
//   使い方: npm run fetch-images
import { writeFile, mkdir } from 'node:fs/promises';
import path from 'node:path';

const OUT_DIR = path.resolve(process.env.ASSETS_DIR || 'assets');
await mkdir(OUT_DIR, { recursive: true });

// 被写体がなるべく多様になるよう選んだ固定ID（再現性のため固定）
const IDS = [
  10, 20, 24, 27, 28, 29, 30, 33, 37, 40, 42, 48, 49, 52, 58, 63, 65, 66, 73,
  76, 82, 84, 88, 91, 96, 100, 106, 110, 116, 119, 122, 128, 133, 142, 146,
  152, 160, 164, 175, 180,
];

console.log(`${IDS.length} 枚をダウンロードします → ${OUT_DIR}\n`);
let ok = 0;
for (const id of IDS) {
  const url = `https://picsum.photos/id/${id}/512/512`;
  try {
    const res = await fetch(url);
    if (!res.ok) {
      console.warn(`  skip id=${id} (${res.status})`);
      continue;
    }
    const buf = Buffer.from(await res.arrayBuffer());
    const file = path.join(OUT_DIR, `picsum_${String(id).padStart(3, '0')}.jpg`);
    await writeFile(file, buf);
    ok++;
    process.stdout.write(`\r  取得: ${ok}/${IDS.length}   `);
  } catch (e) {
    console.warn(`\n  失敗 id=${id}: ${e.message}`);
  }
}
console.log(`\n\n完了 ✓  ${ok} 枚を assets/ に保存しました。次に: npm run build-index`);
