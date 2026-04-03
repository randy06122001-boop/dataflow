"""LLM-powered natural language query engine for DataFrames.

Connects to LM Studio's OpenAI-compatible API (localhost:1234) by default.
Translates natural language questions into pandas operations and returns answers.
"""

import pandas as pd
import json
import logging
import io
import sys
from typing import Any, Dict, List, Optional
from openai import OpenAI

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """You are a data analysis assistant. You are given a pandas DataFrame called `df` and a user question.

DATASET SCHEMA:
{schema}

SAMPLE DATA (first 5 rows):
{sample}

DATASET STATISTICS:
{stats}

Your job:
1. Write Python code using pandas to answer the user's question.
2. The code MUST use the variable `df` (already loaded).
3. Store the final answer in a variable called `result`.
4. `result` should be a string, number, DataFrame, or Series — something printable.
5. Do NOT import pandas — it's already available as `pd`.
6. Do NOT read any files — `df` is already in memory.
7. Only output the Python code block. No explanations.

Example:
User: What is the average closing price?
```python
result = df['Close'].mean()
```

User: Show me the top 5 tickers by volume
```python
result = df.groupby('Ticker')['Volume'].sum().nlargest(5)
```
"""


class LLMQueryEngine:
    """Natural language query engine using a local LLM to generate pandas code.
    
    Args:
        df: The DataFrame to query against.
        api_base: LM Studio API endpoint (default: http://localhost:1234/v1)
        model: Model name (default: auto-detected from LM Studio)
        api_key: API key (default: "lm-studio" for local)
    """

    def __init__(
        self,
        df: pd.DataFrame,
        api_base: str = "http://localhost:1234/v1",
        model: str = "local-model",
        api_key: str = "lm-studio",
    ):
        self.df = df
        self.client = OpenAI(base_url=api_base, api_key=api_key)
        self.model = model
        self.history: List[Dict[str, Any]] = []

        # Pre-compute schema info
        self._schema = self._build_schema()
        self._sample = self.df.head(5).to_string()
        self._stats = self._build_stats()

    def _build_schema(self) -> str:
        lines = []
        for col in self.df.columns:
            dtype = str(self.df[col].dtype)
            nunique = self.df[col].nunique()
            nulls = self.df[col].isnull().sum()
            lines.append(f"  - {col}: {dtype} ({nunique} unique, {nulls} nulls)")
        return "\n".join(lines)

    def _build_stats(self) -> str:
        buf = io.StringIO()
        desc = self.df.describe(include="all")
        buf.write(desc.to_string())
        buf.write(f"\n\nTotal rows: {len(self.df)}")
        buf.write(f"\nTotal columns: {len(self.df.columns)}")
        return buf.getvalue()

    def query(self, question: str) -> Dict[str, Any]:
        """Ask a natural language question about the data.
        
        Returns:
            dict with keys: question, code, result, success, error
        """
        system_msg = SYSTEM_PROMPT.format(
            schema=self._schema,
            sample=self._sample,
            stats=self._stats,
        )

        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": system_msg},
                    {"role": "user", "content": question},
                ],
                temperature=0.1,
                max_tokens=1024,
            )

            raw = response.choices[0].message.content.strip()
            code = self._extract_code(raw)

            # Execute the generated code safely
            result = self._execute_code(code)

            entry = {
                "question": question,
                "code": code,
                "result": str(result),
                "success": True,
                "error": None,
            }

        except Exception as e:
            logger.error(f"LLM query failed: {e}")
            entry = {
                "question": question,
                "code": None,
                "result": None,
                "success": False,
                "error": str(e),
            }

        self.history.append(entry)
        return entry

    def _extract_code(self, raw: str) -> str:
        """Extract Python code from LLM response (handles markdown code blocks)."""
        if "```python" in raw:
            code = raw.split("```python")[1].split("```")[0]
        elif "```" in raw:
            code = raw.split("```")[1].split("```")[0]
        else:
            code = raw
        return code.strip()

    def _execute_code(self, code: str) -> Any:
        """Execute generated pandas code against the DataFrame."""
        # Restricted namespace
        namespace = {
            "df": self.df.copy(),
            "pd": pd,
            "np": __import__("numpy"),
            "result": None,
        }

        # Block dangerous operations
        blocked = ["import os", "import sys", "subprocess", "exec(", "eval(", 
                    "open(", "__import__", "shutil", "pathlib"]
        for b in blocked:
            if b in code:
                raise ValueError(f"Blocked operation detected: {b}")

        exec(code, namespace)
        result = namespace.get("result")

        if result is None:
            raise ValueError("Code did not set a 'result' variable.")

        return result

    def chat(self):
        """Interactive chat loop for terminal usage."""
        print("\n🔍 DataFlow LLM Query Engine")
        print(f"   Dataset: {len(self.df)} rows × {len(self.df.columns)} columns")
        print(f"   Columns: {', '.join(self.df.columns[:10])}{'...' if len(self.df.columns) > 10 else ''}")
        print("   Type 'quit' to exit, 'history' to see past queries.\n")

        while True:
            try:
                question = input("📊 Ask: ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\nGoodbye.")
                break

            if not question:
                continue
            if question.lower() in ("quit", "exit", "q"):
                break
            if question.lower() == "history":
                for i, h in enumerate(self.history):
                    status = "✓" if h["success"] else "✗"
                    print(f"  {status} [{i+1}] {h['question']}")
                continue

            result = self.query(question)

            if result["success"]:
                print(f"\n💡 Code:\n{result['code']}\n")
                print(f"📈 Result:\n{result['result']}\n")
            else:
                print(f"\n❌ Error: {result['error']}\n")
