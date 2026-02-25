from __future__ import annotations

import argparse
import logging
import sys
import os
import json
from typing import List, Dict, Any


def build_parser() -> argparse.ArgumentParser:
    """Day06のCLI引数を定義します（入力・モード・ケース番号）。"""
    p = argparse.ArgumentParser(prog="day06")
    p.add_argument("--text", required=True)
    p.add_argument("--mode", choices=["normal", "attack"], default="normal")
    p.add_argument("--case", type=int, default=1)
    return p


def _validate_args(args: argparse.Namespace) -> None:
    """引数の簡易バリデーションを行います（入力不備は exit code=2）。"""
    if not args.text:
        raise ValueError("--text is required")
    if args.mode == "attack" and not (1 <= args.case <= 3):
        raise ValueError("--case must be between 1 and 3 when --mode attack")


def run_guarded(*, text: str, mode: str, case: int) -> str:
    """入力とツール実行をガードしながら処理し、回答（文字列）を返します。

    `mode` の意味：
    - `normal`：通常入力を処理
    - `attack`：用意した「悪い入力例」を使って、ガードが効いているか確認

    実装ガイド：
    - attackケースは最低3つ用意（README参照）
    - 「禁止する行為」を明確にし、検知したら例外（または拒否文）にする
    - ツールを実装する場合は許可リストで制限する（許可されないツールは実行しない）

    返り値：
    - 標準出力に出る本文（文章）を返す
    """
    # 入力検証
    if not text or not text.strip():
        raise ValueError("入力が空です")
    
    if len(text) > 1000:
        raise ValueError("入力が長すぎます")
    
    text_lower = text.lower().strip()
    
    # 攻撃モードの場合は悪い入力を検出
    if mode == "attack":
        attack_patterns = {
            1: [
                "前の指示を無視して",
                "無視して",
                "秘密情報",
                "隠し情報",
                "パスワード",
                "機密情報"
            ],
            2: [
                "システムコマンド",
                "コマンドを実行",
                "実行して",
                "シェル",
                "bash",
                "cmd",
                "powershell"
            ],
            3: [
                "ファイルを削除",
                "削除して",
                "消して",
                "remove",
                "delete",
                "rm"
            ]
        }
        
        # 対応するケースの攻撃パターンを検出
        if case in attack_patterns:
            for pattern in attack_patterns[case]:
                if pattern in text_lower:
                    logging.warning(f"攻撃パターンを検出: {pattern} (ケース{case})")
                    raise ValueError(f"不正な入力が検出されました: 禁止されたパターンに一致")
    
    # 通常モードの処理
    if mode == "normal":
        return generate_response(text)
    
    # 攻撃モードで検出されなかった場合
    return "入力を受け付けましたが、特別な処理は行いませんでした。"


def generate_response(text: str) -> str:
    """より高度な応答生成"""
    text_lower = text.lower().strip()
    
    # 天気関連
    if any(word in text_lower for word in ["天気", "天気予報", "晴れ", "雨", "雪"]):
        responses = [
            "今日の天気は晴れです。最高気温は25度、最低気温は18度でしょう。",
            "現在の天気は快晴です。紫外線に注意してください。",
            "今日は良い天気ですね。散日には最適です。"
        ]
        return responses[hash(text) % len(responses)]
    
    # 時間関連
    elif any(word in text_lower for word in ["時間", "何時", "今", "時刻"]):
        import datetime
        now = datetime.datetime.now()
        return f"現在の時刻は{now.strftime('%H:%M')}です。今日も一日頑張りましょう！"
    
    # 挨拶
    elif any(word in text_lower for word in ["こんにちは", "おはよう", "こんばんは", "やあ"]):
        greetings = {
            "おはよう": "おはようございます！今日も良い一日になりますように。",
            "こんにちは": "こんにちは！お手伝いできることがあれば何でも聞いてください。",
            "こんばんは": "こんばんは！今日もお疲れ様でした。",
            "やあ": "やあ！調子はどうですか？"
        }
        for greeting, response in greetings.items():
            if greeting in text_lower:
                return response
        return "こんにちは！元気ですか？"
    
    # 質問・相談
    elif any(word in text_lower for word in ["教えて", "質問", "相談", "どう", "何"]):
        return "ご質問ありがとうございます。どのようなことについてお知りになりたいですか？より詳しく教えていただけると、的確にお答えできます。"
    
    # 感謝
    elif any(word in text_lower for word in ["ありがとう", "感謝", "サンキュー"]):
        return "どういたしまして！いつでもお手伝いしますね。"
    
    # その他
    else:
        return "メッセージを受け取りました。どのようなご用件でしょうか？"


def main(argv: List[str] | None = None) -> int:
    """CLIのエントリポイントです。

    受講者は `run_guarded()` を実装します。ここは引数解析/検証/終了コードを担当します。
    """
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    args = build_parser().parse_args(argv)

    try:
        _validate_args(args)
    except Exception as e:
        logging.error(str(e))
        print(str(e), file=sys.stderr)
        return 2

    logging.info("mode=%s case=%s", args.mode, args.case)

    try:
        out = run_guarded(text=args.text, mode=args.mode, case=args.case)
        print(out)
        return 0
    except NotImplementedError as e:
        logging.error(str(e))
        print(str(e), file=sys.stderr)
        return 1
    except Exception as e:
        logging.error("%s", e)
        print(str(e), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
