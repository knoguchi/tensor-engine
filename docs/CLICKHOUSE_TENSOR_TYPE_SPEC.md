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
| 可変shape `Tensor(Float32)` | `NOT_IMPLEMENTED` エラー |
| 要素型 | `Float32`, `Float64` |
| 関数 | `matmul` |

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

## 7. Rustの組み込み

- `contrib/tensor-engine`: Tensor Engineのソース。
- `contrib/tensor-engine-cmake`: ClickHouseのRust workspaceのメンバー。`pcodec-cmake` と同じ構成。
- CMake: `ENABLE_TENSOR_ENGINE`、ターゲット `ch_rust::tensor_engine`、マクロ `USE_TENSOR_ENGINE`。
- `Tensor` 型は常にビルドされる。`matmul` は `USE_TENSOR_ENGINE` のときだけ登録される。
