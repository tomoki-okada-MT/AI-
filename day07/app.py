from __future__ import annotations

import argparse
import logging
import sys
import re
import json
import boto3
import os
from dotenv import load_dotenv
from typing import List, Dict, Any, TypedDict

def build_parser() -> argparse.ArgumentParser:
    """Day07のCLI引数を定義します（入力と分類モード）。"""
    p = argparse.ArgumentParser(prog="day07")
    p.add_argument("--text", required=True)
    p.add_argument("--mode", choices=["llm", "rule"], default="rule")
    return p


def _validate_args(args: argparse.Namespace) -> None:
    """引数の簡易バリデーションを行います（入力不備は exit code=2）。"""
    if not args.text:
        raise ValueError("--text is required")


# 状態型定義
class GraphState(TypedDict):
    input: str
    intent: str
    output: str
    errors: List[str]


def invoke_bedrock(*, prompt: str, region: str, model_id: str, temperature: float = 0.7, max_tokens: int = 1000) -> str:
    """AWS Bedrockを呼び出してLLM応答を取得"""
    try:
        client = boto3.client('bedrock-runtime', region_name=region)
        
        body = {
            "anthropic_version": "bedrock-2023-05-31",
            "max_tokens": max_tokens,
            "temperature": temperature,
            "messages": [
                {
                    "role": "user",
                    "content": prompt
                }
            ]
        }
        
        response = client.invoke_model(
            modelId=model_id,
            body=json.dumps(body)
        )
        
        response_body = json.loads(response['body'].read())
        return response_body['content'][0]['text']
        
    except Exception as e:
        logging.error(f"Bedrock呼び出しエラー: {e}")
        # 例外を再発生させてフォールバックを有効にする
        raise e


def search_with_llm(query: str) -> str:
    """LLMを使用して情報検索と回答生成"""
    try:
        region = os.getenv('AWS_REGION', 'us-east-1')
        model_id = os.getenv('BEDROCK_MODEL_ID', 'anthropic.claude-3-haiku-20240307-v1')
        
        prompt = f"""以下の質問について、最新の情報を含めて詳しく回答してください。もし特定の事実について不明な点がある場合は、その旨を明記してください。

質問: {query}

回答:"""
        
        return invoke_bedrock(
            prompt=prompt,
            region=region,
            model_id=model_id
        )
    except Exception as e:
        logging.warning(f"Bedrock呼び出し失敗、フォールバックを使用: {e}")
        # フォールバック：簡易的な応答
        return f"「{query}」についての情報です。現在、詳細な検索機能は利用できません。一般的な情報として、このトピックについては関連するドキュメントや最新情報を確認することをお勧めします。"


def classify_intent_rule(text: str) -> str:
    """ルールベースでintentを分類"""
    text_lower = text.lower().strip()
    
    # RAG系のキーワード
    rag_keywords = ["教えて", "について", "調べて", "知りたい", "とは"]
    # 要約系のキーワード
    summary_keywords = ["要約", "まとめ", "短く", "要点"]
    # タスク分解系のキーワード
    task_keywords = ["手順", "方法", "やり方", "実装", "ステップ"]
    
    if any(keyword in text_lower for keyword in rag_keywords):
        return "rag"
    elif any(keyword in text_lower for keyword in summary_keywords):
        return "summary"
    elif any(keyword in text_lower for keyword in task_keywords):
        return "task"
    else:
        return "default"


def classify_intent_llm(text: str) -> str:
    """LLMベースでintentを分類（簡易実装）"""
    text_lower = text.lower().strip()
    
    # 簡易的なLLM風の分類ロジック
    if any(word in text_lower for word in ["教えて", "知りたい", "調べて"]):
        return "rag"
    elif any(word in text_lower for word in ["要約", "まとめ"]):
        return "summary"
    elif any(word in text_lower for word in ["手順", "方法", "実装"]):
        return "task"
    else:
        return "default"


def process_rag(state: GraphState) -> GraphState:
    """RAG処理ノード（Bedrock LLM使用）"""
    logging.info("RAG分岐に入りました")
    state["intent"] = "rag"
    
    # LLMを使用して情報検索と回答生成
    llm_result = search_with_llm(state["input"])
    state["output"] = llm_result
    
    return state


def process_summary(state: GraphState) -> GraphState:
    """要約処理ノード"""
    logging.info("要約分岐に入りました")
    state["intent"] = "summary"
    state["output"] = f"要約結果：「{state['input'][:50]}...」を要約しました。主要なポイントは3つです。"
    return state


def process_task(state: GraphState) -> GraphState:
    """タスク分解処理ノード"""
    logging.info("タスク分解分岐に入りました")
    state["intent"] = "task"
    state["output"] = f"タスク計画：「{state['input']}」の実装手順を作成しました。1.要件定義 2.設計 3.実装 4.テスト"
    return state


def process_default(state: GraphState) -> GraphState:
    """デフォルト処理ノード"""
    logging.info("デフォルト分岐に入りました")
    state["intent"] = "default"
    state["output"] = f"一般応答：「{state['input']}」を受け付けました。通常の処理を行います。"
    return state


def run_graph(*, text: str, mode: str) -> str:
    """LangGraphで「分類→分岐→処理」を実行し、最終出力（文字列）を返します。

    mode:
    - `rule`：ルール（キーワード等）でintentを決めて分岐
    - `llm`：LLMでintentを分類して分岐

    受け入れ基準（README）：
    - 分岐が最低2パターンある
    - どの分岐に入ったかがログで分かる
    - 分類不能時のフォールバックがある
    """
    # 初期状態を設定
    state: GraphState = {
        "input": text,
        "intent": "",
        "output": "",
        "errors": []
    }
    
    try:
        # ノード1：入力を分類する
        logging.info(f"入力テキスト: {text}")
        logging.info(f"分類モード: {mode}")
        
        if mode == "rule":
            intent = classify_intent_rule(text)
            logging.info("ルールベースで分類を実行")
        else:  # mode == "llm"
            intent = classify_intent_llm(text)
            logging.info("LLMベースで分類を実行")
        
        state["intent"] = intent
        logging.info(f"分類結果: {intent}")
        
        # ノード2：intentに応じて処理を分岐する
        if intent == "rag":
            state = process_rag(state)
        elif intent == "summary":
            state = process_summary(state)
        elif intent == "task":
            state = process_task(state)
        else:
            state = process_default(state)
        
        # ノード3：最終出力を整形する
        logging.info(f"最終出力: {state['output']}")
        
        return state["output"]
        
    except Exception as e:
        error_msg = f"グラフ処理エラー: {e}"
        logging.error(error_msg)
        state["errors"].append(error_msg)
        return f"処理中にエラーが発生しました: {e}"


def main(argv: List[str] | None = None) -> int:
    """CLIのエントリポイントです。

    受講者は `run_graph()` を実装します。ここは引数解析/検証/終了コードを担当します。
    """
    # .envファイルを読み込む
    load_dotenv()
    
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    args = build_parser().parse_args(argv)

    try:
        _validate_args(args)
    except Exception as e:
        logging.error(str(e))
        print(str(e), file=sys.stderr)
        return 2

    logging.info("mode=%s", args.mode)

    try:
        out = run_graph(text=args.text, mode=args.mode)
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

