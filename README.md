# SigLIP2 日本語テキスト → 2Dアセット検索デモ

ゲーム制作の2Dアセット（イラスト・ロゴ・アイコン・UI）を、**日本語のテキスト**で検索できるデモです。**Vercel に静的サイトとしてデプロイ**でき、実行時のサーバー側 ML や API キーは不要です。

- **画像埋め込み**: ビルド前にローカルで事前計算 → `public/embeddings.bin`（Float32バイナリ, 1万点でも約30MB）
- **画像本体**: **Vercel Blob** に配信（公開URLを `public/metadata.json` に格納）。リポジトリには画像を入れない
- **テキスト埋め込み**: ブラウザ内で [Transformers.js](https://huggingface.co/docs/transformers.js) が SigLIP2 の text タワーを実行（初回のみ約280MB DL、以降キャッシュ）
- **検索**: ブラウザ内でコサイン類似度（1万件でも数ミリ秒）
- **モデル**: [`onnx-community/siglip2-base-patch16-224-ONNX`](https://huggingface.co/onnx-community/siglip2-base-patch16-224-ONNX)（多言語 Gemma トークナイザ = 日本語対応）

---

## 構成の考え方（1万点スケール）

| 課題 | 対策 |
| --- | --- |
| 埋め込みを JSON にすると 1万点で90MB超 | **Float32 バイナリ** `embeddings.bin`（約30MB）にする |
| 1万枚をリポジトリに入れると Git/Vercel の制限に当たる | **Vercel Blob** に置き、URL だけメタデータに持つ |
| 巨大モデルを Vercel で動かせない | 画像は事前計算、テキストのみブラウザで推論 |

デプロイされたアプリは **静的ファイルのみ**（`embeddings.bin` + `metadata.json` + JS/CSS）。Blob URL は公開なので、**アプリ側にトークンは不要**です（トークンはローカルのインデックス構築時のみ使用）。

---

## 操作手順（ステップごと）

### STEP 0. Node.js 20.19+ を用意
```bash
# 未導入なら nvm 推奨
curl -o- https://raw.githubusercontent.com/nvm-sh/nvm/v0.40.1/install.sh | bash
# 端末を開き直してから
nvm install 20 && nvm use 20
node -v   # v20.x を確認
```

### STEP 1. 依存関係をインストール
```bash
cd siglip2demo
npm install
```

### STEP 2. Vercel Blob ストアを作成してトークンを取得
1. [vercel.com](https://vercel.com) → 対象プロジェクト（未作成なら STEP 6 で作ってから戻ってもOK）→ **Storage → Create Database → Blob** を選び、ストアを作成
2. 表示される **`BLOB_READ_WRITE_TOKEN`**（`vercel_blob_rw_...`）をコピー
3. ローカルに `.env.local` を作成して貼り付け:
   ```bash
   cp .env.local.example .env.local
   # .env.local を編集して BLOB_READ_WRITE_TOKEN=... を設定
   ```
   > CLI 派なら `npm i -g vercel && vercel link && vercel env pull .env.local` でも取得できます。

### STEP 3. 検索対象の画像を `assets/` に置く
- 本番アセットが未用意なら、まず**動作確認用サンプル**で試作:
  ```bash
  npm run fetch-images     # サンプル画像を assets/ に取得
  ```
- 自分の2Dアセットがあるなら、そのファイルを `assets/` にコピー（`.png` / `.jpg` / `.webp` など）。
  > 最初は数百点で試し、うまくいったら1万点に増やすのがおすすめです。`assets/` の中身は Git にはコミットされません。

### STEP 4. インデックスを構築（アップロード + 埋め込み計算）
```bash
npm run build-index
```
このコマンドが自動で行うこと:
1. 各画像の**サムネイル(webp, 最大512px)を生成**
2. **Vercel Blob にアップロード**して公開URLを取得
3. **SigLIP2 で画像埋め込みを計算**
4. `public/embeddings.bin` と `public/metadata.json` を書き出し

> 1点ごとに `.cache/index` へ保存するため、**途中で止まっても再実行で続きから再開**できます（1万点向け）。初回はモデル(vision, 約370MB)を HF からDLします。CPU では1点あたり数十〜百ms程度なので、1万点は数十分かかります。

### STEP 5. ローカルで動作確認
```bash
npm run dev
# → http://localhost:5173 を開く
```
検索ボックスに日本語（例:「剣を持った騎士」「設定画面のUI」「炎のエフェクト」）を入力。初回はブラウザが text モデル(約280MB)を取得するため進捗バーが出ます。

### STEP 6. Vercel へデプロイ

`public/embeddings.bin` と `public/metadata.json` は**コミットします**（画像は Blob 上なのでコミット不要）。Vercel が実行するのは `vite build`（静的ビルド）だけです。

**GitHub 連携（推奨）:**
```bash
git init
git add -A
git commit -m "SigLIP2 Japanese 2D-asset search demo"
git branch -M main
git remote add origin https://github.com/<you>/<repo>.git
git push -u origin main
```
→ [vercel.com](https://vercel.com) → **Add New… → Project** でリポジトリを Import（設定は自動検出のままでOK。Framework: **Vite**）。以降 `main` への push で自動デプロイ。

**または Vercel CLI:**
```bash
npm i -g vercel
vercel --prod
```

> デプロイ側の環境変数は不要です（Blob URL は公開でメタデータに埋め込み済み）。STEP 2 で作った Blob ストアと同じ Vercel アカウント/プロジェクトである必要もありません。

### STEP 7. 1万点へ拡張する
1. `assets/` に全アセットを入れる（既存分は `.cache` があるので再アップロード・再計算されません）
2. `npm run build-index` を再実行（追加分だけ処理 → `embeddings.bin` / `metadata.json` を更新）
3. `git add -A && git commit && git push`（または `vercel --prod`）で再デプロイ

---

## スケールとコストの目安（1万点）

| 項目 | 目安 |
| --- | --- |
| `public/embeddings.bin` | 約 30MB（Float32×768次元）※int8化すれば約8MB |
| `public/metadata.json` | 約 1〜2MB |
| Vercel Blob ストレージ | webpサムネイル約20〜40KB×1万 ≈ **200〜400MB** |
| ブラウザ初回DL | text モデル約280MB（以降キャッシュ）+ `embeddings.bin` 約30MB |
| 検索レイテンシ | 1万×768 の内積 ≈ 数ミリ秒 |

> Vercel Blob の無料枠・料金は [Vercel の料金ページ](https://vercel.com/pricing) を確認してください。

---

## カスタマイズ

- **精度 ↑ / DLサイズ ↑**: `src/siglip.ts` の text モデル `dtype: 'q8'` → `'fp16'`（約565MB）
- **高速化（対応環境）**: `src/siglip.ts` の `device: 'wasm'` → `'webgpu'`
- **サムネイル画質/サイズ**: `.env.local` の `THUMB_MAX`（既定512）
- **表示件数**: `src/App.tsx` の `search(emb, index, 48)` の第3引数
- **サンプルクエリ**: `src/App.tsx` の `EXAMPLES`
- **埋め込みを int8 化して軽量化**: `scripts/build-index.mjs` の書き出しを int8+スケールに変更（要フロント側対応）

---

## 仕組み（データフロー）

```
[ビルド前 / ローカル]
  assets/*.png ─┬─ sharp(webp) ─► Vercel Blob ─► 公開URL ─┐
               └─ SiglipVisionModel ─► L2正規化 ─► 埋め込み ┴─► public/embeddings.bin
                                                              └─► public/metadata.json {name,url}

[実行時 / ブラウザ]
  日本語クエリ ─► GemmaTokenizer + SiglipTextModel ─► L2正規化 ─► クエリ埋め込み
                                                                 │
        embeddings.bin(事前計算) ── 内積(cos類似度) ── 上位48件 ──┴─► metadata.url の画像を表示
```

---

## トラブルシューティング

| 症状 | 対処 |
| --- | --- |
| `BLOB_READ_WRITE_TOKEN が未設定です` | STEP 2 を実施し `.env.local` にトークンを記載 |
| `metadata.json を読み込めません` | `npm run build-index` を実行したか確認 |
| `build-index` で画像が無いと出る | `assets/` に画像を置くか `npm run fetch-images` |
| Blob アップロードで 403/認証エラー | トークンが正しいストアのものか、権限があるか確認 |
| 途中で止まった | 同じ `npm run build-index` を再実行すれば続きから再開 |
| 画像が表示されない | `metadata.json` の `url`（Blob URL）にブラウザで直接アクセスできるか確認 |
| モデルDLが遅い/失敗 | ネットワーク確認。text モデルは初回のみ約280MB |

---

## 主要ファイル

```
siglip2demo/
├─ src/
│  ├─ App.tsx        UI（検索ボックス・結果グリッド・進捗表示）
│  ├─ siglip.ts      インデックス読込 + テキストエンコード + 検索（ブラウザ）
│  └─ styles.css
├─ scripts/
│  ├─ build-index.mjs         Blobアップロード + 埋め込み計算（Node・再開可能）
│  └─ fetch-sample-images.mjs サンプル画像取得（任意）
├─ assets/          元画像（Git非コミット。Blobへアップロード）
├─ public/
│  ├─ embeddings.bin  （生成物・コミットする）
│  └─ metadata.json   （生成物・コミットする）
├─ .env.local        BLOB_READ_WRITE_TOKEN（Git非コミット）
├─ vercel.json
└─ vite.config.ts
```
