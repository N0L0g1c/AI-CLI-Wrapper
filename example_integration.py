#!/usr/bin/env python3
"""
Example: How to integrate the AI Agent CLI Wrapper with your existing AI agent
"""

from agent_wrapper import AgentWrapper

def example_basic_usage():
    """Basic usage example."""
    print("=== Basic Usage Example ===\n")
    
    # Initialize the wrapper
    wrapper = AgentWrapper(config_path='agent_config.yaml')
    
    # Generate a simple response
    response = wrapper.generate("What is the capital of France?")
    print(f"Response: {response}\n")


def example_chat_with_history():
    """Example of using chat with message history."""
    print("=== Chat with History Example ===\n")
    
    wrapper = AgentWrapper(config_path='agent_config.yaml')
    
    # Build conversation history
    messages = [
        {"role": "system", "content": "You are a helpful coding assistant."},
        {"role": "user", "content": "What is Python?"},
        {"role": "assistant", "content": "Python is a high-level programming language."},
        {"role": "user", "content": "What are its main features?"}
    ]
    
    # Get response with context
    response = wrapper.chat(messages)
    print(f"Response: {response}\n")


def example_switch_providers():
    """Example of switching between different LLM providers."""
    print("=== Switch Providers Example ===\n")
    
    wrapper = AgentWrapper(config_path='agent_config.yaml')
    
    # Use OpenAI
    print("Using OpenAI:")
    wrapper.config['llm']['provider'] = 'openai'
    wrapper.provider = wrapper._initialize_provider()
    response = wrapper.generate("Say hello in one word")
    print(f"OpenAI: {response}\n")
    
    # Switch to Anthropic (if configured)
    try:
        print("Using Anthropic:")
        wrapper.config['llm']['provider'] = 'anthropic'
        wrapper.provider = wrapper._initialize_provider()
        response = wrapper.generate("Say hello in one word")
        print(f"Anthropic: {response}\n")
    except Exception as e:
        print(f"Anthropic not available: {e}\n")


def example_custom_agent():
    """Example of wrapping your own AI agent class."""
    print("=== Custom Agent Integration Example ===\n")
    
    class MyAIAgent:
        """Example AI agent that uses the wrapper."""
        
        def __init__(self, config_path='agent_config.yaml'):
            self.wrapper = AgentWrapper(config_path=config_path)
            self.conversation_history = []
        
        def ask(self, question: str) -> str:
            """Ask a question to the AI agent."""
            # Add to conversation history
            self.conversation_history.append({"role": "user", "content": question})
            
            # Get response
            response = self.wrapper.chat(self.conversation_history)
            
            # Add response to history
            self.conversation_history.append({"role": "assistant", "content": response})
            
            return response
        
        def reset(self):
            """Reset the conversation history."""
            self.conversation_history = []
    
    # Use the custom agent
    agent = MyAIAgent()
    
    print("Question 1:", agent.ask("What is machine learning?"))
    print("\nQuestion 2:", agent.ask("Give me a simple example"))
    print("\nQuestion 3:", agent.ask("Explain that in more detail"))


def example_with_parameters():
    """Example of using custom parameters."""
    print("=== Custom Parameters Example ===\n")
    
    wrapper = AgentWrapper(config_path='agent_config.yaml')
    
    # Generate with custom temperature (more creative)
    response = wrapper.generate(
        "Write a creative story about a robot",
        temperature=0.9,
        max_tokens=500
    )
    print(f"Creative response: {response}\n")
    
    # Generate with lower temperature (more focused)
    response = wrapper.generate(
        "Explain quantum computing",
        temperature=0.3,
        max_tokens=1000
    )
    print(f"Focused response: {response}\n")


if __name__ == '__main__':
    print("AI Agent CLI Wrapper - Integration Examples\n")
    print("=" * 50 + "\n")
    
    try:
        # Run examples
        example_basic_usage()
        example_chat_with_history()
        example_switch_providers()
        example_custom_agent()
        example_with_parameters()
        
        print("\n" + "=" * 50)
        print("All examples completed!")
        
    except Exception as e:
        print(f"\nError running examples: {e}")
        print("Make sure you have:")
        print("1. Created agent_config.yaml with your API keys")
        print("2. Installed required packages: pip install -r requirements.txt")
        print("3. Installed at least one LLM provider SDK")

