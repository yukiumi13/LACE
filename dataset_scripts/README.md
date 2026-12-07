# Agent data

WebShop and HotPotQA data are built locally from their upstream releases. The question ids
of every split are tracked in `*/ids/`, so the builders reproduce the paper's splits.
TextWorldCook needs no local data (games come from `LACE2/LACE-TextWorldCook`),
but it needs Java and `ulimit -u 65536` for the TextWorldExpress JVM, and
`third_party/tale_suite` on `PYTHONPATH`.

## WebShop

Put the WebShop release data ([princeton-nlp/WebShop](https://github.com/princeton-nlp/WebShop):
`items_shuffle.json`, `items_ins_v2.json`, `items_human_ins.json`) in `$WEBSHOP_DIR/raw`, then:

```bash
export WEBSHOP_DIR=/path/to/webshop
# offline store: products, goals, bm25s index (needs spaCy + en_core_web_sm)
python -I dataset_scripts/webshop/prepare_store.py --raw $WEBSHOP_DIR/raw --out $WEBSHOP_DIR/lace
# eval goals and the training set
PYTHONPATH=. python dataset_scripts/webshop/make_sets.py --store $WEBSHOP_DIR/lace --out $WEBSHOP_DIR
```

## HotPotQA

```bash
export HOTPOTQA_DIR=/path/to/hotpotqa
hf download hotpotqa/hotpot_qa --repo-type dataset --revision 1908d6af --include "fullwiki/*" \
    --local-dir $HOTPOTQA_DIR/hotpotqa__hotpot_qa
hf download BeIR/hotpotqa --repo-type dataset --include "corpus/*" --local-dir $HOTPOTQA_DIR/BeIR__hotpotqa
# BM25 index over the BeIR corpus (CPU, ~5.2M passages)
python -m lace.eval.hotpotqa.retrieval build \
    --corpus $HOTPOTQA_DIR/BeIR__hotpotqa/corpus/corpus-00000-of-00001.parquet \
    --out $HOTPOTQA_DIR/bm25s_title_text_stem
# eval500 / dev1000 question sets and the 10k training set
python dataset_scripts/hotpotqa/make_subsets.py \
    --src $HOTPOTQA_DIR/hotpotqa__hotpot_qa/fullwiki --out $HOTPOTQA_DIR/lace_subsets
python dataset_scripts/hotpotqa/make_train_set.py \
    --src $HOTPOTQA_DIR/hotpotqa__hotpot_qa/fullwiki --out $HOTPOTQA_DIR/lace_train10000 --n 10000
```
