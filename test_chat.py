import httpx
import json

BASE_URL = "http://localhost:8000/api/v1"

QUESTIONS = [
    "Cuanto se gasto en total por categoria?",
    "De esas categorias, cual tiene el mayor gasto promedio por transaccion?",
    "Muéstrame las 5 transacciones con menor confianza de estandarizacion",
    "De esas transacciones de baja confianza, a que paises pertenecen?",
    "Como se distribuyen las transacciones por canal de pago?",
    "Cual es el merchant mas frecuente en Mexico?",
]


def pretty(data: dict) -> None:
    print(json.dumps(data, ensure_ascii=False, indent=2))


def main() -> None:
    session_id = None

    with httpx.Client(timeout=60) as client:
        for i, question in enumerate(QUESTIONS, start=1):
            print(f"\n{'='*60}")
            print(f"[{i}/{len(QUESTIONS)}] {question}")
            print("="*60)

            payload = {"message": question, "session_id": session_id}
            response = client.post(f"{BASE_URL}/chat", json=payload)
            response.raise_for_status()
            data = response.json()

            session_id = data["session_id"]

            print(f"Session: {session_id}")
            print(f"Out of scope: {data['is_out_of_scope']}")

            if data["queries_executed"]:
                for q in data["queries_executed"]:
                    print(f"Tool: {q['tool_name']}({q['parameters']}) -> {q['row_count']} rows")

            print(f"\nAnswer:\n{data['answer']}")


if __name__ == "__main__":
    main()
