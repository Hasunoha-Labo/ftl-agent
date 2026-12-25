# FTL-Agent

[English](README.md) · 日本語

目の前の戦闘に勝ちながら、次の戦闘に必要な資源をどう残すか。戦略ゲーム『FTL: Faster Than Light』を使い、強化学習でこの問いに取り組んでいます。開発中のエージェントで、いずれはゲーム全体のクリアを目指します。条件はAdvanced Editionを有効にした難易度Hard、機体はケストレルAです。

## ゲームなしで学習処理を試す

Gitとuvを用意し、次のコマンドを実行してください。初回はPythonと、バージョンを固定したPyTorchなどのライブラリをダウンロードします。

```sh
git clone https://github.com/Hasunoha-Labo/ftl-agent.git
cd ftl-agent
uv run --locked --group train python -m pytest -q tests_train/test_model.py tests_train/test_ppo.py tests_train/test_layout.py tests_train/test_time_step_gae.py
```

入力をあらかじめ決めて、ニューラルネットワークの出力、行動を選ぶ方策の更新、報酬の計算を確かめます。学習処理全体のテストは `uv run --locked --group train python -m pytest -q tests_train` で実行できます。一部のテストはGitの履歴を参照するため、ダウンロードしたZIPでは実行できません。

## 行動を選んで学習する仕組み

1. [入力を作る処理](learn/encode.py)が観測結果と行動の候補をまとめます。[モデル](learn/model.py)はプレイヤーに見える情報だけで各行動に点数を付けます。
2. 学習中は追加の情報を使って局面の価値を見積もることができます。この推定器からの勾配は、行動を選ぶ側に伝わらないようにしています。プレイ時には推定器を外せます。
3. 強化学習の手法の一つ、[PPO（Proximal Policy Optimization）](learn/ppo.py)で方策を更新します。[ゲーム内の時間を扱うテスト](tests_train/test_time_step_gae.py)では、一時停止中に何度か操作した場合に、その後の報酬が各操作の評価にどう影響するかを確認できます。

## 一度の戦闘での学習効果

実験 `c2-prod8` では**学習前に400戦中15勝、学習後に400戦中252勝**でした。行動はモデルが割り当てた確率に従って抽選しました。学習を10回行い、各回で学習に使わなかった20の開始条件から2通りずつ試しました。同じ開始条件を使った試行を含みます。この結果から、ゲーム全体のクリア率はわかりません。

[戦闘の評価処理](learn/check2.py)、[ゲーム全体の採点処理](learn/fullgame_score.py)、[実験結果の集計](https://github.com/Hasunoha-Labo/research/blob/main/ftl-agent/README.ja.md)を公開しています。

公開版は2026年12月25日のコミット `3194e476` をもとに、Pythonで書いた環境との接続部分、学習処理、テストを収めています。実際に戦闘を行うためのゲーム本体と専用の接続プログラムは別途必要です。ゲームの素材、プレイ記録、学習済みの重みも含まないため、上のテストで当時の勝率を再現することはできません。
