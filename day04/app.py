from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from datetime import datetime
from typing import List, Literal

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.tools import tool
from langchain_aws import ChatBedrock
from dotenv import load_dotenv
from botocore.client import Config


def build_parser() -> argparse.ArgumentParser:
    """Day04のCLI引数を定義します（ユーザー入力テキスト）。"""
    p = argparse.ArgumentParser(prog="day04")
    p.add_argument("--text", required=True)
    return p


def _validate_args(args: argparse.Namespace) -> None:
    """引数の簡易バリデーションを行います（入力不備は exit code=2）。"""
    if not args.text:
        raise ValueError("--text is required")


def run_chain(text: str) -> str:
    """LangChain + Tool calling を使って回答（文字列）を返します。

    この関数を実装すると、`python -m day04.app --text ...` が動くようになります。

    要件（READMEの受け入れ基準）：
    - `today` または `add` のツールを1つ実装し、LLMから1回以上呼び出す
    - ツール引数のバリデーションを入れる（不正なら実行しない）
    - ツール失敗時は安全に失敗する（例外でOK。mainがexit code=1にする）

    ヒント：
    - まずはツールをPython関数として作り、ログで「呼ばれた」ことを確認
    - 次にLLM側のプロンプトで「必要ならツールを使う」よう誘導
    """
    try:
        # 環境変数から設定を取得
        load_dotenv()
        region = os.getenv("AWS_REGION", "ap-northeast-1")
        model_id = os.getenv("BEDROCK_MODEL_ID", "anthropic.claude-3-5-sonnet-20240620-v1:0")
        
        # LangChain Bedrockモデルを初期化
        llm = ChatBedrock(
            model_id=model_id,
            region_name=region,
            temperature=0.1,
            max_tokens=512,
            credentials_profile_name="training",
            config=Config(
                read_timeout=30,
                connect_timeout=10,
                retries={'max_attempts': 3}
            )
        )
        
        # ツールを定義
        @tool
        def today() -> str:
            """今日の日付をYYYY-MM-DD形式で返す"""
            return datetime.now().strftime("%Y-%m-%d")
        
        @tool
        def add(a: int, b: int) -> int:
            """2つの整数を足し算する"""
            return a + b
        
        # ツールをリストにする
        tools = [today, add]
        
        # ツールをLLMにバインド
        llm_with_tools = llm.bind_tools(tools)
        
        # システムプロンプトでツール使用を促す
        system_message = SystemMessage(content="""
あなたはヘルパーAIです。ユーザーの質問に答えるために、必要に応じて以下のツールを使ってください：

利用可能なツール：
- today: 今日の日付をYYYY-MM-DD形式で取得
- add: 2つの整数を足し算する

ツールを使う際は、適切な引数を指定してください。
ツールが不要な場合は、直接回答してください。

重要：ツールを使う必要がある場合は、必ずツールを呼び出してください。
""")
        
        # ユーザー入力
        human_message = HumanMessage(content=text)
        
        # LangChainで実行（ツールをバインドしたLLM）
        response = llm_with_tools.invoke([system_message, human_message])
        
        # ツール呼び出しを確認
        if hasattr(response, 'tool_calls') and response.tool_calls:
            logging.info(f"ツールが呼び出されました: {[tool.get('name', 'unknown') for tool in response.tool_calls]}")
            
            # ツールを実行して結果を取得
            tool_results = []
            for tool_call in response.tool_calls:
                tool_name = tool_call.get('name') if isinstance(tool_call, dict) else tool_call.name
                tool_args = tool_call.get('args') if isinstance(tool_call, dict) else tool_call.args
                
                if tool_name == "today":
                    result = today.invoke({})
                    logging.info(f"todayツール実行結果: {result}")
                elif tool_name == "add":
                    # 引数検証
                    try:
                        a = int(tool_args.get("a", 0))
                        b = int(tool_args.get("b", 0))
                        result = add.invoke({"a": a, "b": b})
                        logging.info(f"addツール実行結果: {a} + {b} = {result}")
                    except (ValueError, TypeError) as e:
                        logging.error(f"addツール引数エラー: {e}")
                        result = f"エラー: 引数が不正です - {e}"
                else:
                    result = f"未知のツール: {tool_name}"
                
                tool_results.append(f"ツール '{tool_name}' の結果: {result}")
            
            # ツール結果を含めて再度LLMに問い合わせ
            followup_message = HumanMessage(content=f"""
ツールの実行結果:
{chr(10).join(tool_results)}

この結果を踏まえて、元の質問「{text}」に答えてください。
""")
            
            final_response = llm_with_tools.invoke([system_message, followup_message])
            return final_response.content
        else:
            logging.info("ツールは呼び出されませんでした")
            return response.content
            
    except Exception as e:
        logging.error(f"ツール実行エラー: {str(e)}")
        raise Exception(f"LangChainまたはツール実行でエラーが発生しました: {str(e)}")


def main(argv: List[str] | None = None) -> int:
    """CLIのエントリポイントです。

    受講者は `run_chain()` の実装に集中し、ここは原則編集しません。
    """
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        _validate_args(args)
    except Exception as e:
        logging.error(str(e))
        print(str(e), file=sys.stderr)
        return 2

    try:
        out = run_chain(args.text)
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
