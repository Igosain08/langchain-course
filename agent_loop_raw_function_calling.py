from dotenv import load_dotenv

load_dotenv()
import ollama
from langsmith import traceable
max_iterations=10
model="qwen3.5:9b"

@traceable(run_type="tool")
def get_product_price(product: str) ->float:
    """Look up the price of a product in the catalog.

    The catalog uses generic product names, not brands or models.
    Available products: laptop, headphones, keyboard.
    Pass the product name in lowercase, e.g. "laptop".
    """
    print(f"  >> Executing get_product_price (product='{product}')")
    prices= {"laptop":1299,"headphones": 499 ,"keyboard" : 199}
    return prices.get(product.lower().strip(),0)

@traceable(run_type="tool")
def apply_discount(price: float, discount_tier: str ) -> float:
    "apply discount according to the price according to the tier. available tiers are bronze, silver and gold"
    print(f"  >> Executing apply_discount(price = '{price}', discount_tier='{discount_tier}')")
    discount_percentages={"bronze":.05, "silver": .12, 'gold': .25}
    return round(price * (1-discount_percentages[discount_tier.lower().strip()]),2)


# This is exactly what LangChain's @tool decorator generates automatically
# from the function's type hints and docstring.
tools_for_llm = [
    {
        "type": "function",
        "function": {
            "name": "get_product_price",
            "description": "Look up the price of a product in the catalog.",
            "parameters": {
                "type": "object",
                "properties": {
                    "product": {
                        "type": "string",
                        "description": "The product name, e.g. 'laptop', 'headphones', 'keyboard'",
                    },
                },
                "required": ["product"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "apply_discount",
            "description": "Apply a discount tier to a price and return the final price. Available tiers: bronze, silver, gold.",
            "parameters": {
                "type": "object",
                "properties": {
                    "price": {"type": "number", "description": "The original price"},
                    "discount_tier": {
                        "type": "string",
                        "description": "The discount tier: 'bronze', 'silver', or 'gold'",
                    },
                },
                "required": ["price", "discount_tier"],
            },
        },
    },
]

#agent loop


@traceable(name="ollama chat", run_type='llm')
def ollama_chat_traced(messages):
    return ollama.chat(model=model, tools=tools_for_llm, messages=messages)

@traceable(name= "Langchain Agent Loop")
def run_agent(question: str):
    tools_dict = {
        "get_product_price": get_product_price,
        "apply_discount": apply_discount,
    }
   
    
    print(f"Question: {question}")
    print("=" * 60)

    messages = [
        {
            "role": "system",
            "content": (
                "You are a helpful shopping assistant. "
                "You have access to a product catalog tool "
                "and a discount tool.\n\n"
                "STRICT RULES — you must follow these exactly:\n"
                "1. NEVER guess or assume any product price. "
                "You MUST call get_product_price first to get the real price.\n"
                "2. Only call apply_discount AFTER you have received "
                "a price from get_product_price. Pass the exact price "
                "returned by get_product_price — do NOT pass a made-up number.\n"
                "3. NEVER calculate discounts yourself using math. "
                "Always use the apply_discount tool.\n"
                "4. If the user does not specify a discount tier, "
                "ask them which tier to use — do NOT assume one."
            ),
        },
        {"role": "user", "content": question},
    ]
    for iteration in range(max_iterations):
        print(f"\n--- Iteration {iteration} ---")
        response= ollama_chat_traced(messages=messages)
        ai_message= response.message
        tool_calls = ai_message.tool_calls

        if not tool_calls:
            print(f"\nFinal Answer: {ai_message.content}")
            return ai_message.content
        tool_call = tool_calls[0]
        tool_name = tool_call.function.name
        tool_args = tool_call.function.arguments  # already a dict
        print(f"  [Tool Selected] {tool_name} with args: {tool_args}")
        tool_to_use = tools_dict.get(tool_name)
        if tool_to_use is None:
            raise ValueError(f"Tool '{tool_name}' not found")
        observation = tool_to_use(**tool_args)  # plain function, no .invoke()
        messages.append(ai_message)
        messages.append(
            {"role": "tool", "content": str(observation), "tool_name": tool_name}
        )
    
    print("ERROR: Max iterations reached without a final answer")
    return None
         

if __name__ == "__main__":
    print("hello Langchain agent (.bind_tools)!")
    print()
    result = run_agent("What is the price of the laptop after applying gold discount?")