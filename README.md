
# ragas-context-relevance

MIRACL (ja) を使って、検索結果（埋め込み類似度で取得した Top-K コンテキスト）が質問に対してどれだけ関連しているかを評価するための小さなスクリプト集です。

評価方法は2種類あります。

- `eval_llm.py`: LLMに「OK / Partial / NG」を付けてもらう（説明文も保存）
- `eval_ragas.py`: Ragas の `ContextRelevance` 指標で 0〜1 のスコアを出し、`OK/Partial/NG` に変換して保存

## 前提

- Python: `>= 3.12`（`pyproject.toml` の `requires-python` を参照）
- 必要パッケージ: `datasets`, `openai`, `langchain-openai`, `ragas`

リポジトリ直下に `cache/` が作られ、サンプルデータや埋め込み、評価結果が保存されます。

## 環境変数

このプロジェクトは外部APIを使います。最低限、以下を設定してください。

- `HF_ACCESS_TOKEN`:
	- `create_sample.py` が Hugging Face から MIRACL の dev セットを取得するために使います。
	- `datasets.load_dataset(..., token=os.environ["HF_ACCESS_TOKEN"])` を呼んでいます。
- `OPENAI_API_KEY`:
	- `calc_recall.py`（埋め込み生成）, `eval_llm.py`（LLM評価）, `eval_ragas.py`（RagasでLLM評価）で OpenAI API を使います。

## 典型的な実行順

1. サンプルデータセットを作る（クエリ100件 + コーパス10,000件）
2. 埋め込みを作って Recall@K をざっくり見る（任意）
3. LLM で評価する（`eval_llm.py` または `eval_ragas.py`）

以降の各スクリプトは「同じ `cache/` を共有する」設計になっています。

## `create_sample.py`

MIRACL の日本語データから、評価用に小さなサブセットを作って `cache/` に保存します。

### 入力

- Hugging Face Hub（ネットワーク）

### 出力

- `cache/sample_queries_100.pkl`
	- MIRACL dev の先頭100件（質問、`positive_passages` などを含む）
- `cache/sample_corpus_10000.pkl`
	- 正解文書（positive）を必ず含めた上で、残りを負例で埋めたコーパス

### 実行

```zsh
python create_sample.py
```

### メモ

- 既に上記の `pkl` がある場合はキャッシュから読み込みます。
- コーパスは「正解文書 + ランダム負例」で構成されます。

## `calc_recall.py`

`create_sample.py` で作ったクエリ/コーパスに対して、OpenAI embeddings で埋め込みを作り、類似度検索の Recall@K を計算します。

### 入力

- `cache/sample_queries_100.pkl`
- `cache/sample_corpus_10000.pkl`

### 出力

- `cache/embeddings_queries.pkl`（クエリ埋め込み）
- `cache/embeddings_corpus.pkl`（コーパス埋め込み）

> ファイル名は `batch_get_embeddings(..., cache_key)` に依存します。
> 現状は `cache_key="queries"` / `"corpus"` なので上記になります。

### 実行

```zsh
python calc_recall.py
```

### 調整ポイント

- `TOP_K`: デフォルトは `100`（`Recall@100` を出力）
- embeddings モデルは `text-embedding-3-small` 固定です。

## `eval_llm.py`

埋め込み類似度で作った検索結果（Top-K）を、LLM（`gpt-4o`）に評価させて `OK/Partial/NG` を付与します。

このスクリプトは、各クエリについて次の2サンプルを作ります。

- 正解文書を **含む** ように調整した検索結果（`has_positive=True`）
- 正解文書を **含まない** 検索結果（`has_positive=False`）

### 入力

- `cache/embeddings_queries.pkl`
- `cache/embeddings_corpus.pkl`
- `cache/sample_queries_100.pkl`
- `cache/sample_corpus_10000.pkl`

### 出力

- `cache/results/evaluation_results.json`
	- `summary`: 正例/負例それぞれのラベル分布
	- `details`: 各サンプルの評価（理由、検索結果 docid など）
	- `documents`: docid→本文の辞書

### 実行

```zsh
python eval_llm.py
```

### 調整ポイント

- `TOP_K`: 検索結果として評価する件数（デフォルト `10`）
- `NUM_SAMPLES`: 評価するクエリ数（デフォルト `5`）
	- `NUM_SAMPLES > 0` の場合、ランダムに選択
- `BATCH_SIZE`: LLM呼び出しのバッチサイズ（デフォルト `10`）

## `eval_ragas.py`

Ragas の `ContextRelevance`（0〜1）で検索結果の関連度を評価します。
スコアは次のルールで3値ラベルにも変換します。

- `1.0 -> OK`
- `0.0 -> NG`
- それ以外 -> `Partial`

### 入力

- `cache/embeddings_queries.pkl`
- `cache/embeddings_corpus.pkl`
- `cache/sample_queries_100.pkl`
- `cache/sample_corpus_10000.pkl`

### 出力

- `cache/results/evaluation_results.json`
	- `summary`: 正例/負例それぞれの平均スコアとラベル分布
	- `details`: 各サンプルのスコアとラベル（検索結果 docid など）
	- `documents`: docid→本文の辞書

### 実行

```zsh
python eval_ragas.py
```

### 調整ポイント

- `OPENAI_MODEL`: Ragas 内で使うモデル（現状 `gpt-4o`）
- `TOP_K`: 検索結果として評価する件数（デフォルト `10`）
- `NUM_SAMPLES`: 評価するクエリ数（デフォルト `-1` = 全件）
- `BATCH_SIZE`: 非同期でまとめて投げるサイズ（デフォルト `10`）

## よくあるハマりどころ

- `create_sample.py` 実行時に `HF_ACCESS_TOKEN` が無いと `KeyError` になります。
- OpenAI 系は `OPENAI_API_KEY` が無いと失敗します。
- 先に `create_sample.py` を実行して `cache/sample_*.pkl` を作ってください。次工程はそれを前提にしています。

