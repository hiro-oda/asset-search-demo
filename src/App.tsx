import { useCallback, useEffect, useRef, useState } from 'react';
import {
  loadIndex,
  initTextEncoder,
  encodeText,
  search,
  MODEL_REPO,
  type Index,
  type SearchResult,
} from './siglip';

const EXAMPLES = [
  '剣を持った騎士',
  '青い魔法のエフェクト',
  'かわいい動物のアイコン',
  '設定画面のUI',
  'ファンタジーの背景',
  '金貨・コインのアイコン',
  'ロゴ',
  '炎のエフェクト',
];

type ModelState = 'idle' | 'loading' | 'ready' | 'error';

export default function App() {
  const [index, setIndex] = useState<Index | null>(null);
  const [dbError, setDbError] = useState<string | null>(null);

  const [modelState, setModelState] = useState<ModelState>('idle');
  const [progress, setProgress] = useState(0);
  const [progressLabel, setProgressLabel] = useState('');

  const [query, setQuery] = useState('');
  const [results, setResults] = useState<SearchResult[]>([]);
  const [searching, setSearching] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [lastQuery, setLastQuery] = useState('');

  const filesRef = useRef<Record<string, { loaded: number; total: number }>>({});

  // 検索インデックス(embeddings.bin + metadata.json)を読み込む
  useEffect(() => {
    loadIndex()
      .then(setIndex)
      .catch((e) => setDbError(e instanceof Error ? e.message : String(e)));
  }, []);

  const loadModel = useCallback(async () => {
    if (modelState === 'ready') return;
    setModelState('loading');
    setErrorMsg(null);
    try {
      await initTextEncoder((p: unknown) => {
        const ev = p as { status?: string; file?: string; loaded?: number; total?: number };
        if (ev?.status === 'progress' && ev.file) {
          filesRef.current[ev.file] = { loaded: ev.loaded ?? 0, total: ev.total ?? 0 };
          const vals = Object.values(filesRef.current);
          const loaded = vals.reduce((s, v) => s + v.loaded, 0);
          const total = vals.reduce((s, v) => s + v.total, 0);
          setProgress(total ? Math.round((loaded / total) * 100) : 0);
          setProgressLabel(ev.file.split('/').pop() ?? '');
        }
      });
      setModelState('ready');
    } catch (e) {
      setModelState('error');
      setErrorMsg(e instanceof Error ? e.message : String(e));
      throw e;
    }
  }, [modelState]);

  // ページ表示時にモデルを先読み（検索を待たせないため）
  useEffect(() => {
    loadModel().catch(() => {});
    // 初回のみ
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const runSearch = useCallback(
    async (q: string) => {
      const text = q.trim();
      if (!text || !index) return;
      setSearching(true);
      setErrorMsg(null);
      try {
        await loadModel();
        const emb = await encodeText(text);
        setResults(search(emb, index, 48));
        setLastQuery(text);
      } catch (e) {
        setErrorMsg(e instanceof Error ? e.message : String(e));
      } finally {
        setSearching(false);
      }
    },
    [index, loadModel],
  );

  const count = index?.items.length ?? 0;
  const modelBusy = modelState === 'loading';

  return (
    <div className="app">
      <header className="hero">
        <h1>
          2Dアセット <span className="accent">日本語</span> 検索
        </h1>
        <p className="subtitle">
          SigLIP2 による Text-to-Image 検索デモ。日本語のテキストでイラスト・ロゴ・アイコン・UI
          を探せます。テキスト解析はブラウザ内、画像埋め込みは事前計算済み。
        </p>
      </header>

      <form
        className="search-bar"
        onSubmit={(e) => {
          e.preventDefault();
          runSearch(query);
        }}
      >
        <input
          type="text"
          value={query}
          onChange={(e) => setQuery(e.target.value)}
          placeholder="例: 剣を持った騎士、青い魔法のエフェクト、設定画面のUI …"
          aria-label="検索クエリ"
        />
        <button type="submit" disabled={searching || !index}>
          {searching ? '検索中…' : '検索'}
        </button>
      </form>

      <div className="examples">
        {EXAMPLES.map((ex) => (
          <button
            key={ex}
            className="chip"
            onClick={() => {
              setQuery(ex);
              runSearch(ex);
            }}
          >
            {ex}
          </button>
        ))}
      </div>

      <div className="status">
        {dbError && <div className="banner error">インデックスエラー: {dbError}</div>}
        {modelState === 'error' && (
          <div className="banner error">
            モデル読み込みエラー: {errorMsg}
            <button className="link" onClick={() => loadModel().catch(() => {})}>
              再試行
            </button>
          </div>
        )}
        {modelBusy && (
          <div className="banner">
            <div className="progress-row">
              <span>モデル読み込み中… {progressLabel && `(${progressLabel})`}</span>
              <span>{progress}%</span>
            </div>
            <div className="progress-track">
              <div className="progress-fill" style={{ width: `${progress}%` }} />
            </div>
            <small>初回のみ約280MBをダウンロードします（ブラウザにキャッシュされます）。</small>
          </div>
        )}
        {modelState === 'ready' && !searching && results.length === 0 && !errorMsg && (
          <div className="banner ok">準備完了 — {count.toLocaleString()} 点から検索できます。</div>
        )}
        {errorMsg && modelState !== 'error' && <div className="banner error">{errorMsg}</div>}
      </div>

      {results.length > 0 && (
        <section className="results">
          <h2>
            「{lastQuery}」の検索結果 <span className="muted">上位 {results.length} 件</span>
          </h2>
          <div className="grid">
            {results.map((r, i) => (
              <figure className="card" key={r.url}>
                <div className="thumb">
                  <img src={r.url} alt={r.name} loading="lazy" />
                  <span className="rank">#{i + 1}</span>
                </div>
                <figcaption>
                  <span className="name" title={r.name}>
                    {r.name}
                  </span>
                  <span className="score">{r.score.toFixed(3)}</span>
                </figcaption>
              </figure>
            ))}
          </div>
        </section>
      )}

      <footer className="footer">
        <span>
          Model: <code>{MODEL_REPO}</code> · Transformers.js · 画像は Vercel Blob 配信
        </span>
      </footer>
    </div>
  );
}
