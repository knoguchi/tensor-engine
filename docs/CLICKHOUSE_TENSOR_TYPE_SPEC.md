# ClickHouse Tensor Type Specification

ClickHouse側の `Tensor` 型と `matmul` 関数の仕様。計算の意味は `tensor_core_semantics_specification_v0.1.md`、
実行の境界は同書9章のC ABIに従う。

作業ブランチ: ClickHouseの `tensor-type`（upstream master `3688d1d37f76` から作成）

## 1. 範囲

最初の実装で動かすもの:

```sql
SELECT id, matmul(features, (SELECT weights FROM model WHERE version = 1)) AS prediction
FROM inference_data;
```

| 項目 | 最初の実装 |
|---|---|
| 固定shape `Tensor(Float32, [768])` | 対応 |
| 可変shape `Tensor(Float32)` | 対応（2.1節） |
| 要素型 | `Float32`, `Float64`。可変shapeでは `UInt32` も |
| 関数 | `matmul`（固定shapeのみ）、`tensor_run`（7節） |

## 2. 型

```sql
Tensor(T, [d1, d2, ...])
```

- `T` は `Float32` または `Float64`。
- 次元は1個以上、各次元は1以上の整数。
- 1値の大きさは256 MiBまで。
- 要素はrow-major。保存と通信では常にlittle-endian。
- 要素はNULLにならない。値全体のNULLは `Nullable(Tensor(...))` で表す。
- 既定値は全要素0。
- 比較、`ORDER BY`、テーブルのキーは未対応。`Array` にCASTして行う。`GROUP BY` と `DISTINCT` はバイト単位の一致で動く。
- 列の作成とCASTには `allow_experimental_tensor_type = 1` が必要。

### 2.1 可変shape

```sql
Tensor(T)
```

- 値ごとにshapeが違ってよい。`T` は `Float32`、`Float64`、`UInt32`、`Int8`。次元は0でもよい。
- 実体は `Tuple(shape Array(UInt64), data Array(T))` に名前を付けたもの（`Point` と同じ方式）。保存、通信、テキスト、CASTは `Tuple` のまま。
- 値の書き方: `([2, 3], [1, 2, 3, 4, 5, 6])::Tensor(Float32)`。`x.shape` と `x.data` で取り出せる。
- `shape` と `data` の要素数が合うかは、計算に使うときに検査する。違えば `SIZES_OF_ARRAYS_DONT_MATCH`。
- 名前が落ちた同じ構造の `Tuple` も、関数は受け付ける。
- `Tensor(Q8_0)` は8ビットの行列。実体は `Tuple(shape Array(UInt64), data Array(UInt8))` で、`data` は `Q8_0` のブロックのバイト列。`shape` は要素数。計算できるのは `tensor_run` だけ。
- `tensor_run` の重みの列は、型が混ざるなら `Variant(Tensor(Float32), Tensor(Q8_0))` にする。

## 3. 列

`ColumnTensor` は `ColumnFixedString(n)` を1本持つ。`n` は1値のバイト数。

- 1ブロックの全行が連続したメモリに並ぶため、コピーせずに `te_batch` として渡せる。
- `Field` 表現は入れ子の `Array(Float64)`。shapeを含むので、定数を分散クエリで送っても型とshapeが保たれる。

## 4. シリアライズ

- Native / MergeTree: `FixedString(n)` と同じ、行を連結したバイト列。
- 型のバイナリ符号: `0x3B <element_type> <var_uint rank> <var_uint d1> ... <var_uint dN>`
- テキスト: 入れ子の配列。`[1,2,3]`、`[[1,2],[3,4]]`。
- 読み込み時にshapeを検査し、違えば `SIZES_OF_ARRAYS_DONT_MATCH`。

## 5. CAST

| 変換 | 動作 |
|---|---|
| `Array(...)` → `Tensor` | 入れ子の深さ = rank。shapeの不一致はエラー |
| `Tensor` → `Array(...)` | 入れ子の配列に戻す |
| `String` → `Tensor` | テキスト形式を解釈 |
| `Tensor` → 同じ型の `Tensor` | そのまま |
| `Tensor` → 異なるdtype / shape | エラー |

元の値がNULLの行はshapeを検査しない。

## 6. matmul

- 計画時に `te_matmul_resolve(rows = 0)` を呼び、結果の型を決める。
- 実行時に同じ入力型と実際の行数で `te_matmul_resolve` を呼び、`byte_len` 分の出力を確保して `te_matmul` を1回呼ぶ。
- 定数の引数は `is_constant = 1` で1値だけ渡し、行数分に展開しない。
- `JOIN` が同じ値を複数行に割り当てた引数（`ColumnReplicated`）も展開しない。同じ値が続く範囲ごとに、定数として渡す。
- 両方が定数なら1行だけ計算し、結果も定数にする。
- 0行ならEngineを呼ばない。
- NULL: どちらかの引数がNULLの行は結果もNULL。Engineにはnull mapを渡さない。NULL行の中身は0埋めのまま計算され、結果はnull mapで隠れる。
- 引数の型が `Nullable` のとき、結果の型も `Nullable`。

### エラー

| Engine | ClickHouse |
|---|---|
| dtype不一致、未対応dtype | `ILLEGAL_TYPE_OF_ARGUMENT` |
| rank、shape不一致 | `ILLEGAL_TYPE_OF_ARGUMENT` |
| 大きさのオーバーフロー | `TOO_LARGE_ARRAY_SIZE` |
| メモリ不足 | `CANNOT_ALLOCATE_MEMORY` |
| その他 | `LOGICAL_ERROR` |

メッセージには `te_error.message` を含める。型が固定shapeなので、入力の誤りはすべて計画時に見つかる。

## 7. tensor_run

```sql
tensor_run(graph, weights_table, input1, ...)
```

各行で、計算グラフの出力をすべて計算する。

- `graph`: `TENSOR_IR_SPEC.md` 7節のテキスト。定数。
- `weights_table`: 重みのテーブル名。定数。
- `input`: グラフのper-row入力を順番に。固定・可変どちらの `Tensor` でもよい。`NULL` は受け付けない。
- 結果: `Tuple(Tensor(T), ...)`。出力が1つでも `Tuple`。`T` は計画時に決まり、shapeは実行時に決まる。
- 状態を持たない。KVキャッシュのような状態は入力と出力の値として渡す。
- 同じshapeの行が続く範囲をまとめて1回で計算する。
- 定数の引数は行数分に展開しない。全引数が定数なら1行だけ計算して複製する。計画時（`EXPLAIN` を含む）には計算しない。
- `allow_experimental_tensor_type = 1` が必要。

### 重みのテーブル

`MergeTree` 系のテーブルで、次の列を持つ。

| 列 | 型 | 内容 |
|---|---|---|
| `position` | 符号なし整数 | グラフのshared入力の番号。0から連番 |
| `tensor` | `Tensor(T)` | 重み |

### 重みの版とキャッシュ

- 版は、テーブルのUUIDと名前、有効なパーツの名前とチェックサムから作る。テーブルが変われば版が変わる。
- クエリの解析時に版を決めて重みを保持する。実行中にテーブルが変わっても、キャッシュから追い出されても、そのクエリの結果は変わらない。
- 読んだ重みはサーバー全体のキャッシュに置く。大きさはサーバー設定 `tensor_weight_cache_size`（既定16 GiB、上限は他のキャッシュと同じくRAMの割合）。古いものから追い出す。
- 重みのメモリはサーバーのものとして数え、読んだクエリには課金しない。
- キャッシュにあっても、毎回 `position` と `tensor` の `SELECT` 権限を検査する。行ポリシーがあるテーブルは `ACCESS_DENIED`。

### エラー

| Engine | ClickHouse |
|---|---|
| グラフが不正、入力数・重みの数の不一致 | `BAD_ARGUMENTS` |
| dtype、rank、shape不一致 | `BAD_ARGUMENTS` |
| 添字が範囲外 | `ARGUMENT_OUT_OF_BOUND` |
| その他 | 6節と同じ |

## 8. Rustの組み込み

- `contrib/tensor-engine`: Tensor Engineのソース。
- `contrib/tensor-engine-cmake`: ClickHouseのRust workspaceのメンバー。`pcodec-cmake` と同じ構成。
- CMake: `ENABLE_TENSOR_ENGINE`、ターゲット `ch_rust::tensor_engine`、マクロ `USE_TENSOR_ENGINE`。
- `Tensor` 型は常にビルドされる。`matmul` と `tensor_run` は `USE_TENSOR_ENGINE` のときだけ登録される。
