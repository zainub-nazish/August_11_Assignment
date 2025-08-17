from agents import ( Agent, Runner, function_tool,
 input_guardrail, ModelSettings, GuardrailFunctionOutput, 
 InputGuardrailTripwireTriggered, RunContextWrapper,
 OpenAIChatCompletionsModel, RunConfig,
  set_tracing_disabled, TResponseInputItem)
from pydantic import BaseModel

from openai import AsyncOpenAI
from dotenv import load_dotenv
import os
# 📦 Load environment variables from .env file
load_dotenv()
set_tracing_disabled(disabled=True)  # Disable tracing/logging (optional)

# 🔐 Load API Key for Gemini
gemini_api_key = os.getenv("GEMINI_API_KEY")

# 🤖 Setup Gemini Model client
ex_client = AsyncOpenAI(
    api_key=gemini_api_key,
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/"
)

# 📌 Define which Gemini model to use
model = OpenAIChatCompletionsModel(
    model="gemini-2.0-flash",
    openai_client=ex_client
)

# ⚙️ RunConfig for execution
config = RunConfig(
    model=model,
    model_provider=ex_client,
)

# 🎯 UserContext: to store information about user (e.g., name)
class UserContext(BaseModel):
    name: str

# 📚 Sample in-memory "database" of books (title -> author + copies)
book_db = {
    "1984": {"author": "George Orwell", "copies": 3},
    "Python Programming": {"author": "John Doe", "copies": 2},
    "A Brief History of Time": {"author": "Stephen Hawking", "copies": 0},
    "To Kill a Mockingbird": {"author": "Harper Lee", "copies": 4},
    "The Great Gatsby": {"author": "F. Scott Fitzgerald", "copies": 5},
    "Clean Code": {"author": "Robert C. Martin", "copies": 2},
    "The Catcher in the Rye": {"author": "J.D. Salinger", "copies": 1},
    "The Pragmatic Programmer": {"author": "Andrew Hunt & David Thomas", "copies": 3},
    "The Hobbit": {"author": "J.R.R. Tolkien", "copies": 6},
    "Data Science from Scratch": {"author": "Joel Grus", "copies": 2}
}

# 👥 Sample list of valid members
members = {"Zainub", "Nazish", "Amna", "Asharib", "Zohaib"}

# 🔧 Tool: Search for a book
@function_tool
def search_book(title: str) -> str:
    """Search for a book in the catalog by title."""
    info = book_db.get(title)
    if info:
        avail = "available" if info["copies"] > 0 else "not available"
        return f"Book '{title}' by {info['author']} (Copies: {info['copies']}) is {avail}."
    else:
        return f"Book '{title}' not found in our catalog."

# 🔧 Tool: Check availability & membership
@function_tool
def check_availability(member: str, title: str) -> str:
    """Check if member is valid and if the book is available."""
    if member not in members:
        return f"Member '{member}' is not registered. Please register at the library first."
    info = book_db.get(title)
    if not info:
        return f"Book '{title}' not found in our catalog."
    if info["copies"] > 0:
        return f"Book '{title}' is available for borrowing by '{member}'."
    else:
        return f"Book '{title}' is currently not available."

# 🔧 Tool: Provide library timings
@function_tool
def library_timings() -> str:
    """Get library working hours."""
    return "Library hours: Monday to Friday, 9 AM to 6 PM."

# 🛡️ Input Guardrail: Block unrelated queries
@input_guardrail
def library_guardrail(ctx: RunContextWrapper[UserContext], agent: Agent, input_data: str | list[TResponseInputItem]) -> GuardrailFunctionOutput:
    """Block queries that are not about library or books."""
    keywords = ["book", "library", "borrow", "catalog", "available", "title", "author", "member", "timing", "hours"]
    
    # If query does NOT contain any library-related keywords → block it
    if not any(kw in input_data.lower() for kw in keywords):
        return GuardrailFunctionOutput(
            tripwire_triggered=True,
            output_info="Query is not related to the library."
        )
    
    # Otherwise → allow
    return GuardrailFunctionOutput(
        tripwire_triggered=False,
        output_info="Query allowed."
    )

# 📜 Dynamic instructions based on user context (personalized greeting)
def dynamic_instructions(ctx: RunContextWrapper[UserContext], agent: Agent) -> str:
    """Return dynamic instructions using the user's name from context."""
    name = ctx.context.name
    return f"Hello {name}! I am your helpful library assistant. Ask me about our book catalog, availability, or library hours."

# 🤖 Create the Library Assistant Agent
agent = Agent[UserContext](
    name="LibraryAssistant",
    instructions=dynamic_instructions,
    model=model,
    tools=[search_book, check_availability, library_timings],
    input_guardrails=[library_guardrail],
    model_settings=ModelSettings(
        temperature=0.3,
        tool_choice="auto",       # Let model decide when to use tools
        max_tokens=800,           # Response length
        parallel_tool_calls=False # Run tools one by one
    ),
)

# 🚀 Main execution (test cases)
if __name__ == "__main__":
    # List of test queries for different users
    test_cases = [
        (UserContext(name="Zainub"), "Search for 'Python Programming' and check if I can borrow it."),
        # Expected: Ask for membership or confirm borrowing availability

        (UserContext(name="Nazish"), "i need a stroy book jangal"),
        # Expected: Book not found

        (UserContext(name="Amna"), "What time is the library open?"),
        # Expected: Library timings response

        (UserContext(name="Asharib"), "My name is Asharib. Is '1984' available to borrow?"),
        # Expected: Yes, book is available

        (UserContext(name="Zohaib"), "I need book Data Science from Scratch."),
        # Expected: Available, shows copies

        (UserContext(name="Shoaib"), "Who won the World Cup in 2022?"),
        # Expected: Blocked (not library-related)
    ]

    # Loop through test cases and run them
    for user, query in test_cases:
        print(f"\nUser: {user.name} | Query: {query}")
        try:
            result = Runner.run_sync(agent, input=query, context=user, run_config=config)
            print("Agent response:", result.final_output)
        except InputGuardrailTripwireTriggered:
            print("Agent response: Sorry, I can only answer library-related questions.")
