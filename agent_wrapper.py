#!/usr/bin/env python3
"""
AI Agent CLI Wrapper
Makes any AI agent CLI-compatible with configurable LLM selection and API keys.
"""

import os
import sys
import json
import yaml
import argparse
import logging
import subprocess
import re
import shutil
import time
import tempfile
import ast
from typing import Dict, Any, Optional, List, Tuple, Iterator
from pathlib import Path
from abc import ABC, abstractmethod
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.prompt import Prompt, Confirm
from rich import print as rprint
from rich.markdown import Markdown
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn
from rich.live import Live
from rich.columns import Columns
from rich.text import Text
from rich.align import Align
from rich.box import ROUNDED, DOUBLE, HEAVY
from dataclasses import dataclass, asdict
from datetime import datetime

# Import enhanced features
try:
    from enhanced_features import (
        SessionManager, ProjectAwareness, CodeExecutor, 
        CostTracker, EnhancedActionParser, Action, MemoryEntry
    )
    ENHANCED_FEATURES_AVAILABLE = True
except ImportError:
    ENHANCED_FEATURES_AVAILABLE = False
    logger.warning("Enhanced features not available. Install all dependencies.")

# LLM Provider Imports
try:
    from openai import OpenAI
except ImportError:
    OpenAI = None

try:
    import anthropic
except ImportError:
    anthropic = None

try:
    import google.generativeai as genai
except ImportError:
    genai = None

try:
    from mistralai import Mistral
except ImportError:
    Mistral = None

try:
    from cohere import Client as CohereClient
except ImportError:
    CohereClient = None

try:
    from openai import OpenAI as GrokClient
except ImportError:
    GrokClient = None

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

console = Console()


class LLMProvider(ABC):
    """Abstract base class for LLM providers."""
    
    @abstractmethod
    def __init__(self, config: Dict[str, Any]):
        """Initialize the LLM provider with configuration."""
        pass
    
    @abstractmethod
    def generate(self, prompt: str, **kwargs) -> str:
        """Generate a response from the LLM."""
        pass
    
    @abstractmethod
    def chat(self, messages: List[Dict[str, str]], **kwargs) -> str:
        """Chat with the LLM using a message history."""
        pass


class OpenAIProvider(LLMProvider):
    """OpenAI LLM provider."""
    
    def __init__(self, config: Dict[str, Any]):
        if OpenAI is None:
            raise ImportError("openai package not installed. Install with: pip install openai")
        
        api_key = config.get('api_key') or os.getenv('OPENAI_API_KEY')
        if not api_key:
            raise ValueError("OpenAI API key not found in config or OPENAI_API_KEY environment variable")
        
        self.client = OpenAI(api_key=api_key)
        self.model = config.get('model', 'gpt-3.5-turbo')
        self.temperature = config.get('temperature', 0.7)
        self.max_tokens = config.get('max_tokens', 1000)
    
    def generate(self, prompt: str, **kwargs) -> str:
        """Generate a response from OpenAI."""
        model = kwargs.get('model', self.model)
        temperature = kwargs.get('temperature', self.temperature)
        max_tokens = kwargs.get('max_tokens', self.max_tokens)
        
        response = self.client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            temperature=temperature,
            max_tokens=max_tokens
        )
        return response.choices[0].message.content
    
    def chat(self, messages: List[Dict[str, str]], **kwargs) -> str:
        """Chat with OpenAI using message history."""
        model = kwargs.get('model', self.model)
        temperature = kwargs.get('temperature', self.temperature)
        max_tokens = kwargs.get('max_tokens', self.max_tokens)
        
        response = self.client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens
        )
        return response.choices[0].message.content


class AnthropicProvider(LLMProvider):
    """Anthropic Claude LLM provider."""
    
    def __init__(self, config: Dict[str, Any]):
        if anthropic is None:
            raise ImportError("anthropic package not installed. Install with: pip install anthropic")
        
        api_key = config.get('api_key') or os.getenv('ANTHROPIC_API_KEY')
        if not api_key:
            raise ValueError("Anthropic API key not found in config or ANTHROPIC_API_KEY environment variable")
        
        self.client = anthropic.Anthropic(api_key=api_key)
        self.model = config.get('model', 'claude-3-sonnet-20240229')
        self.temperature = config.get('temperature', 0.7)
        self.max_tokens = config.get('max_tokens', 1000)
    
    def generate(self, prompt: str, **kwargs) -> str:
        """Generate a response from Anthropic Claude."""
        model = kwargs.get('model', self.model)
        temperature = kwargs.get('temperature', self.temperature)
        max_tokens = kwargs.get('max_tokens', self.max_tokens)
        
        response = self.client.messages.create(
            model=model,
            max_tokens=max_tokens,
            temperature=temperature,
            messages=[{"role": "user", "content": prompt}]
        )
        return response.content[0].text
    
    def chat(self, messages: List[Dict[str, str]], **kwargs) -> str:
        """Chat with Anthropic Claude using message history."""
        model = kwargs.get('model', self.model)
        temperature = kwargs.get('temperature', self.temperature)
        max_tokens = kwargs.get('max_tokens', self.max_tokens)
        
        # Convert messages format for Anthropic
        anthropic_messages = []
        for msg in messages:
            if msg['role'] == 'system':
                # Anthropic uses system parameter separately
                continue
            anthropic_messages.append({
                "role": msg['role'],
                "content": msg['content']
            })
        
        system_msg = next((m['content'] for m in messages if m['role'] == 'system'), None)
        
        response = self.client.messages.create(
            model=model,
            max_tokens=max_tokens,
            temperature=temperature,
            system=system_msg if system_msg else None,
            messages=anthropic_messages
        )
        return response.content[0].text


class GoogleProvider(LLMProvider):
    """Google Gemini LLM provider."""
    
    def __init__(self, config: Dict[str, Any]):
        if genai is None:
            raise ImportError("google-generativeai package not installed. Install with: pip install google-generativeai")
        
        api_key = config.get('api_key') or os.getenv('GOOGLE_API_KEY')
        if not api_key:
            raise ValueError("Google API key not found in config or GOOGLE_API_KEY environment variable")
        
        genai.configure(api_key=api_key)
        self.model = config.get('model', 'gemini-pro')
        self.temperature = config.get('temperature', 0.7)
        self.max_tokens = config.get('max_tokens', 1000)
        self.client = genai.GenerativeModel(self.model)
    
    def generate(self, prompt: str, **kwargs) -> str:
        """Generate a response from Google Gemini."""
        model_name = kwargs.get('model', self.model)
        temperature = kwargs.get('temperature', self.temperature)
        max_tokens = kwargs.get('max_tokens', self.max_tokens)
        
        model = genai.GenerativeModel(model_name)
        response = model.generate_content(
            prompt,
            generation_config=genai.types.GenerationConfig(
                temperature=temperature,
                max_output_tokens=max_tokens
            )
        )
        return response.text
    
    def chat(self, messages: List[Dict[str, str]], **kwargs) -> str:
        """Chat with Google Gemini using message history."""
        model_name = kwargs.get('model', self.model)
        temperature = kwargs.get('temperature', self.temperature)
        max_tokens = kwargs.get('max_tokens', self.max_tokens)
        
        model = genai.GenerativeModel(model_name)
        chat = model.start_chat(history=[])
        
        # Convert messages to Gemini format
        for msg in messages:
            if msg['role'] == 'user':
                chat.send_message(msg['content'])
            elif msg['role'] == 'assistant':
                # Gemini doesn't support assistant messages in history directly
                pass
        
        response = chat.send_message(messages[-1]['content'])
        return response.text


class MistralProvider(LLMProvider):
    """Mistral AI LLM provider."""
    
    def __init__(self, config: Dict[str, Any]):
        if Mistral is None:
            raise ImportError("mistralai package not installed. Install with: pip install mistralai")
        
        api_key = config.get('api_key') or os.getenv('MISTRAL_API_KEY')
        if not api_key:
            raise ValueError("Mistral API key not found in config or MISTRAL_API_KEY environment variable")
        
        self.client = Mistral(api_key=api_key)
        self.model = config.get('model', 'mistral-medium')
        self.temperature = config.get('temperature', 0.7)
        self.max_tokens = config.get('max_tokens', 1000)
    
    def generate(self, prompt: str, **kwargs) -> str:
        """Generate a response from Mistral AI."""
        model = kwargs.get('model', self.model)
        temperature = kwargs.get('temperature', self.temperature)
        max_tokens = kwargs.get('max_tokens', self.max_tokens)
        
        response = self.client.chat.complete(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            temperature=temperature,
            max_tokens=max_tokens
        )
        return response.choices[0].message.content
    
    def chat(self, messages: List[Dict[str, str]], **kwargs) -> str:
        """Chat with Mistral AI using message history."""
        model = kwargs.get('model', self.model)
        temperature = kwargs.get('temperature', self.temperature)
        max_tokens = kwargs.get('max_tokens', self.max_tokens)
        
        response = self.client.chat.complete(
            model=model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens
        )
        return response.choices[0].message.content


class CohereProvider(LLMProvider):
    """Cohere LLM provider."""
    
    def __init__(self, config: Dict[str, Any]):
        if CohereClient is None:
            raise ImportError("cohere package not installed. Install with: pip install cohere")
        
        api_key = config.get('api_key') or os.getenv('COHERE_API_KEY')
        if not api_key:
            raise ValueError("Cohere API key not found in config or COHERE_API_KEY environment variable")
        
        self.client = CohereClient(api_key=api_key)
        self.model = config.get('model', 'command')
        self.temperature = config.get('temperature', 0.7)
        self.max_tokens = config.get('max_tokens', 1000)
    
    def generate(self, prompt: str, **kwargs) -> str:
        """Generate a response from Cohere."""
        model = kwargs.get('model', self.model)
        temperature = kwargs.get('temperature', self.temperature)
        max_tokens = kwargs.get('max_tokens', self.max_tokens)
        
        response = self.client.generate(
            model=model,
            prompt=prompt,
            temperature=temperature,
            max_tokens=max_tokens
        )
        return response.generations[0].text
    
    def chat(self, messages: List[Dict[str, str]], **kwargs) -> str:
        """Chat with Cohere using message history."""
        # Cohere doesn't have a direct chat API, so we'll use generate with context
        model = kwargs.get('model', self.model)
        temperature = kwargs.get('temperature', self.temperature)
        max_tokens = kwargs.get('max_tokens', self.max_tokens)
        
        # Build context from message history
        context = "\n".join([f"{m['role']}: {m['content']}" for m in messages[:-1]])
        prompt = f"{context}\nuser: {messages[-1]['content']}\nassistant:"
        
        response = self.client.generate(
            model=model,
            prompt=prompt,
            temperature=temperature,
            max_tokens=max_tokens
        )
        return response.generations[0].text


class GrokProvider(LLMProvider):
    """xAI Grok LLM provider (uses OpenAI-compatible API)."""
    
    def __init__(self, config: Dict[str, Any]):
        if GrokClient is None:
            raise ImportError("openai package not installed. Install with: pip install openai")
        
        api_key = config.get('api_key') or os.getenv('XAI_API_KEY') or os.getenv('GROK_API_KEY')
        if not api_key:
            raise ValueError("Grok API key not found in config or XAI_API_KEY/GROK_API_KEY environment variable")
        
        # xAI uses OpenAI-compatible API with custom base URL
        self.client = GrokClient(
            api_key=api_key,
            base_url="https://api.x.ai/v1"
        )
        # Available models: grok-beta, grok-2, grok-2-vision-1212, grok-code, grok-code-fast-1,
        # grok-3, grok-3-mini, grok-4, grok-4-fast, grok-4-fast-reasoning, grok-4-fast-non-reasoning, grok-4-slow
        self.model = config.get('model', 'grok-beta')
        self.temperature = config.get('temperature', 0.7)
        self.max_tokens = config.get('max_tokens', 1000)
    
    def generate(self, prompt: str, **kwargs) -> str:
        """Generate a response from Grok."""
        model = kwargs.get('model', self.model)
        temperature = kwargs.get('temperature', self.temperature)
        max_tokens = kwargs.get('max_tokens', self.max_tokens)
        
        response = self.client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            temperature=temperature,
            max_tokens=max_tokens
        )
        return response.choices[0].message.content
    
    def chat(self, messages: List[Dict[str, str]], **kwargs) -> str:
        """Chat with Grok using message history."""
        model = kwargs.get('model', self.model)
        temperature = kwargs.get('temperature', self.temperature)
        max_tokens = kwargs.get('max_tokens', self.max_tokens)
        
        response = self.client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens
        )
        return response.choices[0].message.content


class LLMProviderFactory:
    """Factory for creating LLM provider instances."""
    
    PROVIDERS = {
        'openai': OpenAIProvider,
        'anthropic': AnthropicProvider,
        'google': GoogleProvider,
        'gemini': GoogleProvider,  # Alias
        'mistral': MistralProvider,
        'cohere': CohereProvider,
        'grok': GrokProvider,
        'xai': GrokProvider  # Alias
    }
    
    @classmethod
    def create(cls, provider_name: str, config: Dict[str, Any]) -> LLMProvider:
        """Create an LLM provider instance."""
        provider_name = provider_name.lower()
        
        if provider_name not in cls.PROVIDERS:
            available = ', '.join(cls.PROVIDERS.keys())
            raise ValueError(f"Unknown provider: {provider_name}. Available providers: {available}")
        
        provider_class = cls.PROVIDERS[provider_name]
        return provider_class(config)


class FileManager:
    """Manages file operations for the agent with optional jail directory."""
    
    def __init__(self, console: Console, jail_dir: str = None):
        self.console = console
        self.jail_dir = Path(jail_dir).resolve() if jail_dir else None
        self.work_dir = self.jail_dir if self.jail_dir else Path.cwd()
        
        # Create jail directory if it doesn't exist
        if self.jail_dir:
            self.jail_dir.mkdir(parents=True, exist_ok=True)
            self.console.print(f"[cyan]Jail directory enabled: {self.jail_dir}[/cyan]")
    
    def _validate_path(self, file_path: str) -> Tuple[bool, Path, str]:
        """Validate that a path is within the jail directory if enabled."""
        try:
            path = Path(file_path)
            
            # If relative, resolve relative to work_dir
            if not path.is_absolute():
                path = self.work_dir / path
            
            # Resolve to absolute path
            path = path.resolve()
            
            # If jail is enabled, ensure path is within jail
            if self.jail_dir:
                try:
                    # Check if path is within jail directory
                    path.relative_to(self.jail_dir)
                except ValueError:
                    # Path is outside jail directory
                    return False, path, f"Path is outside jail directory: {self.jail_dir}"
            
            return True, path, ""
        
        except Exception as e:
            return False, Path(file_path), f"Invalid path: {e}"
    
    def create_file(self, file_path: str, content: str, overwrite: bool = False) -> Tuple[bool, str]:
        """Create a file with the given content (jail-aware)."""
        try:
            # Validate path is within jail
            valid, path, error = self._validate_path(file_path)
            if not valid:
                return False, error
            
            # Check if file exists
            if path.exists() and not overwrite:
                return False, f"File {path} already exists. Use overwrite=True to replace it."
            
            # Create parent directories if needed (within jail)
            path.parent.mkdir(parents=True, exist_ok=True)
            
            # Write file
            with open(path, 'w', encoding='utf-8') as f:
                f.write(content)
            
            self.console.print(f"[green]✓ Created file: {path}[/green]")
            return True, f"File {path} created successfully"
        
        except Exception as e:
            return False, f"Error creating file: {e}"
    
    def read_file(self, file_path: str) -> Tuple[bool, str]:
        """Read a file and return its content (jail-aware)."""
        try:
            # Validate path is within jail
            valid, path, error = self._validate_path(file_path)
            if not valid:
                return False, error
            
            if not path.exists():
                return False, f"File {path} does not exist"
            
            with open(path, 'r', encoding='utf-8') as f:
                content = f.read()
            
            return True, content
        
        except Exception as e:
            return False, f"Error reading file: {e}"
    
    def edit_file(self, file_path: str, content: str, mode: str = 'replace') -> Tuple[bool, str]:
        """Edit a file (jail-aware). Mode can be 'replace', 'append', or 'prepend'."""
        try:
            # Validate path is within jail
            valid, path, error = self._validate_path(file_path)
            if not valid:
                return False, error
            
            if mode == 'replace':
                return self.create_file(str(path), content, overwrite=True)
            elif mode == 'append':
                success, existing = self.read_file(str(path))
                if not success:
                    return self.create_file(str(path), content)
                new_content = existing + '\n' + content
                return self.create_file(str(path), new_content, overwrite=True)
            elif mode == 'prepend':
                success, existing = self.read_file(str(path))
                if not success:
                    return self.create_file(str(path), content)
                new_content = content + '\n' + existing
                return self.create_file(str(path), new_content, overwrite=True)
            else:
                return False, f"Unknown mode: {mode}. Use 'replace', 'append', or 'prepend'"
        
        except Exception as e:
            return False, f"Error editing file: {e}"
    
    def delete_file(self, file_path: str) -> Tuple[bool, str]:
        """Delete a file (jail-aware)."""
        try:
            # Validate path is within jail
            valid, path, error = self._validate_path(file_path)
            if not valid:
                return False, error
            
            if not path.exists():
                return False, f"File {path} does not exist"
            
            if path.is_file():
                path.unlink()
                self.console.print(f"[yellow]✓ Deleted file: {path}[/yellow]")
                return True, f"File {path} deleted successfully"
            else:
                return False, f"{path} is not a file"
        
        except Exception as e:
            return False, f"Error deleting file: {e}"
    
    def list_files(self, directory: str = None) -> Tuple[bool, List[str]]:
        """List files in a directory (jail-aware)."""
        try:
            if directory:
                # Validate directory path is within jail
                valid, path, error = self._validate_path(directory)
                if not valid:
                    return False, []
            else:
                path = self.work_dir
            
            if not path.exists():
                return False, []
            
            files = [str(f.relative_to(self.work_dir)) for f in path.iterdir()]
            return True, files
        
        except Exception as e:
            return False, []


class CommandExecutor:
    """Safely executes terminal commands with optional jail directory."""
    
    # Dangerous commands that should require confirmation
    DANGEROUS_PATTERNS = [
        r'rm\s+-rf',
        r'del\s+/[sf]',
        r'format\s+',
        r'fdisk',
        r'mkfs',
        r'dd\s+if=',
        r'>\s+/dev/',
        r'chmod\s+[0-7]{3,4}',
    ]
    
    def __init__(self, console: Console, require_confirmation: bool = True, jail_dir: str = None):
        self.console = console
        self.require_confirmation = require_confirmation
        self.jail_dir = Path(jail_dir).resolve() if jail_dir else None
        self.work_dir = self.jail_dir if self.jail_dir else Path.cwd()
        
        if self.jail_dir:
            self.jail_dir.mkdir(parents=True, exist_ok=True)
    
    def is_dangerous(self, command: str) -> bool:
        """Check if a command is potentially dangerous."""
        command_lower = command.lower().strip()
        for pattern in self.DANGEROUS_PATTERNS:
            if re.search(pattern, command_lower):
                return True
        return False
    
    def execute(self, command: str, confirm: bool = None) -> Tuple[bool, str, str]:
        """Execute a shell command. Returns (success, stdout, stderr)."""
        if confirm is None:
            confirm = self.require_confirmation
        
        # Check if dangerous
        if self.is_dangerous(command) and confirm:
            self.console.print(f"[red]⚠ Warning: Potentially dangerous command detected![/red]")
            self.console.print(f"[yellow]Command: {command}[/yellow]")
            if not Confirm.ask("Do you want to proceed?"):
                return False, "", "Command cancelled by user"
        
        try:
            # Determine shell based on OS for better cross-platform support
            if os.name == 'nt':  # Windows
                # Use PowerShell on Windows for better command support
                shell = True
                # PowerShell handles both cmd and PowerShell commands
                shell_cmd = command
            else:  # Unix-like (Linux, macOS)
                # Use default shell (bash/sh) on Unix-like systems
                shell = True
                shell_cmd = command
            
            # Execute command (cross-platform compatible, jail-aware)
            # Commands are executed in the jail directory if enabled
            result = subprocess.run(
                shell_cmd,
                shell=shell,
                cwd=str(self.work_dir),  # Commands run in jail directory if enabled
                capture_output=True,
                text=True,
                timeout=300,  # 5 minute timeout
                # Ensure proper encoding for both platforms
                encoding='utf-8',
                errors='replace'
            )
            
            if result.returncode == 0:
                self.console.print(f"[green]✓ Command executed successfully[/green]")
                return True, result.stdout, result.stderr
            else:
                self.console.print(f"[red]✗ Command failed (return code: {result.returncode})[/red]")
                return False, result.stdout, result.stderr
        
        except subprocess.TimeoutExpired:
            return False, "", "Command timed out after 5 minutes"
        except Exception as e:
            return False, "", f"Error executing command: {e}"


class AgenticMode:
    """Enhanced agentic mode with advanced features."""
    
    def __init__(self, wrapper: 'AgentWrapper'):
        self.wrapper = wrapper
        
        # Get jail directory from config
        agentic_config = wrapper.config.get('agentic', {})
        jail_dir = agentic_config.get('jail_directory')
        
        self.file_manager = FileManager(wrapper.console, jail_dir=jail_dir)
        self.command_executor = CommandExecutor(
            wrapper.console,
            require_confirmation=agentic_config.get('require_confirmation', True),
            jail_dir=jail_dir
        )
        self.action_history = []
        
        # Enhanced features
        if ENHANCED_FEATURES_AVAILABLE:
            self.session_manager = SessionManager()
            
            # Pass jail directory to project awareness if enabled
            agentic_config = wrapper.config.get('agentic', {})
            jail_dir = agentic_config.get('jail_directory')
            jail_path = Path(jail_dir).resolve() if jail_dir else None
            
            self.project_awareness = ProjectAwareness(jail_dir=jail_path)
            self.code_executor = CodeExecutor(work_dir=self.file_manager.work_dir)
            self.cost_tracker = CostTracker()
            self.enhanced_parser = EnhancedActionParser()
            
            # Auto-create session if enabled
            if agentic_config.get('auto_session', True):
                self.session_manager.create_session()
        else:
            self.session_manager = None
            self.project_awareness = None
            self.code_executor = None
            self.cost_tracker = None
            self.enhanced_parser = None
    
    def parse_action(self, response: str) -> Optional[Dict[str, Any]]:
        """Parse AI response for action commands. Enhanced with multi-action support."""
        # Use enhanced parser if available
        if self.enhanced_parser:
            actions = self.enhanced_parser.parse_actions(response)
            if actions:
                # Return first action for backward compatibility, but store all
                self._pending_actions = actions[1:] if len(actions) > 1 else []
                return {
                    'type': actions[0].type,
                    'target': actions[0].target,
                    'content': actions[0].content,
                    'parameters': actions[0].parameters,
                    'full_response': response,
                    'all_actions': [asdict(a) for a in actions]
                }
        
        # Fallback to basic parsing
        action_patterns = {
            'CREATE_FILE': r'CREATE_FILE:\s*(.+?)(?:\n|$)',
            'EDIT_FILE': r'EDIT_FILE:\s*(.+?)(?:\n|$)',
            'DELETE_FILE': r'DELETE_FILE:\s*(.+?)(?:\n|$)',
            'EXECUTE': r'EXECUTE:\s*(.+?)(?:\n|$)',
            'READ_FILE': r'READ_FILE:\s*(.+?)(?:\n|$)',
        }
        
        for action_type, pattern in action_patterns.items():
            match = re.search(pattern, response, re.IGNORECASE | re.MULTILINE)
            if match:
                return {
                    'type': action_type,
                    'target': match.group(1).strip(),
                    'full_response': response
                }
        
        return None
    
    def extract_file_content(self, response: str, file_path: str) -> str:
        """Extract file content from AI response. Enhanced with better parsing."""
        if self.enhanced_parser:
            return self.enhanced_parser.extract_file_content(response, file_path)
        
        # Fallback to basic extraction
        code_block_pattern = r'```(?:\w+)?\n(.*?)```'
        matches = re.findall(code_block_pattern, response, re.DOTALL)
        if matches:
            return matches[-1]
        
        path_pattern = rf'{re.escape(file_path)}[:\s]+\n(.*?)(?=\n[A-Z_]+:|$)'
        match = re.search(path_pattern, response, re.DOTALL)
        if match:
            return match.group(1).strip()
        
        return response
    
    def execute_action(self, action: Dict[str, Any]) -> Tuple[bool, str]:
        """Execute a parsed action. Enhanced with code execution and more actions."""
        action_type = action['type']
        target = action['target']
        response = action.get('full_response', '')
        content = action.get('content')
        
        try:
            if action_type == 'CREATE_FILE':
                if not content:
                    content = self.extract_file_content(response, target)
                success, message = self.file_manager.create_file(target, content, overwrite=True)
                self._record_action('CREATE_FILE', target, success, message)
                return success, message
            
            elif action_type == 'EDIT_FILE':
                if not content:
                    content = self.extract_file_content(response, target)
                mode = action.get('parameters', {}).get('mode', 'replace')
                success, message = self.file_manager.edit_file(target, content, mode=mode)
                self._record_action('EDIT_FILE', target, success, message)
                return success, message
            
            elif action_type == 'DELETE_FILE':
                success, message = self.file_manager.delete_file(target)
                self._record_action('DELETE_FILE', target, success, message)
                return success, message
            
            elif action_type == 'READ_FILE':
                success, content = self.file_manager.read_file(target)
                self._record_action('READ_FILE', target, success, content if success else content)
                return success, content if success else content
            
            elif action_type == 'EXECUTE':
                success, stdout, stderr = self.command_executor.execute(target)
                output = stdout if success else stderr
                self._record_action('EXECUTE', target, success, output)
                return success, output
            
            elif action_type == 'EXECUTE_CODE' and self.code_executor:
                # Execute code directly
                lang = action.get('parameters', {}).get('language', 'python')
                if lang == 'python':
                    success, stdout, stderr = self.code_executor.execute_python(target)
                elif lang == 'node' or lang == 'javascript':
                    success, stdout, stderr = self.code_executor.execute_node(target)
                else:
                    success, stdout, stderr = self.code_executor.execute_shell(target)
                
                output = stdout if success else stderr
                self._record_action('EXECUTE_CODE', target, success, output)
                return success, output
            
            elif action_type == 'SEARCH_FILES':
                # Search for files
                pattern = target
                success, files = self.file_manager.list_files()
                if success:
                    matching = [f for f in files if pattern.lower() in f.lower()]
                    result = '\n'.join(matching) if matching else "No files found"
                    self._record_action('SEARCH_FILES', pattern, True, result)
                    return True, result
                return False, "Could not list files"
            
            elif action_type == 'GIT_COMMIT' and self.project_awareness and self.project_awareness.git_info.get('is_git_repo'):
                # Git commit
                message = target or "Auto-commit from AI agent"
                success, stdout, stderr = self.command_executor.execute(f'git commit -am "{message}"')
                output = stdout if success else stderr
                self._record_action('GIT_COMMIT', message, success, output)
                return success, output
            
            else:
                return False, f"Unknown action type: {action_type}"
        
        except Exception as e:
            error_msg = f"Error executing action: {e}"
            self._record_action(action_type, target, False, error_msg)
            return False, error_msg
    
    def _record_action(self, action_type: str, target: str, success: bool, result: str):
        """Record an action to history and session."""
        self.action_history.append({
            'type': action_type,
            'target': target,
            'success': success,
            'timestamp': datetime.now().isoformat()
        })
        
        if self.session_manager:
            action_obj = Action(type=action_type, target=target)
            self.session_manager.save_action(action_obj, result, success)
    
    def agentic_chat(self, initial_prompt: str = None):
        """Start an enhanced agentic chat session where the AI can perform actions."""
        # Build enhanced system prompt
        system_prompt = """You are an advanced AI assistant with the ability to perform actions in the terminal and interact with the file system.

AVAILABLE ACTIONS:
- CREATE_FILE: path/to/file - Create a new file (include content in code blocks)
- EDIT_FILE: path/to/file - Edit existing file (use mode: replace/append/prepend)
- DELETE_FILE: path/to/file - Delete a file (be careful!)
- READ_FILE: path/to/file - Read file contents
- EXECUTE: command - Execute shell command
- EXECUTE_CODE: code - Execute Python/Node code directly
- SEARCH_FILES: pattern - Search for files matching pattern
- GIT_COMMIT: message - Commit changes to git

ACTION FORMAT:
When performing actions, use this format:
CREATE_FILE: example.py

```python
# File content here
print("Hello")
```

Or use JSON format for multiple actions:
```json
[
  {"type": "CREATE_FILE", "target": "file1.py", "content": "code here"},
  {"type": "EXECUTE", "target": "python file1.py"}
]
```

IMPORTANT:
- Always think step-by-step for complex tasks
- Read files before editing them
- Test code before committing
- Be careful with destructive operations
- Use project context to understand the codebase"""
        
        # Add jail/workspace information
        agentic_config = self.wrapper.config.get('agentic', {})
        jail_dir = agentic_config.get('jail_directory')
        if jail_dir:
            system_prompt += f"\n\nWORKSPACE RESTRICTION:\n"
            system_prompt += f"- All file operations are restricted to: {jail_dir}\n"
            system_prompt += f"- You cannot access files outside this directory\n"
        
        # Add project context if available
        if self.project_awareness:
            context = self.project_awareness.get_context()
            if context.get('project_type'):
                system_prompt += f"\n\nPROJECT CONTEXT:\n"
                system_prompt += f"- Project Type: {context['project_type']}\n"
                if context.get('dependencies'):
                    system_prompt += f"- Dependencies: {', '.join(context['dependencies'][:10])}\n"
                if context.get('git_info', {}).get('is_git_repo'):
                    system_prompt += f"- Git Branch: {context['git_info'].get('branch', 'unknown')}\n"
                    if context['git_info'].get('has_changes'):
                        system_prompt += "- Has uncommitted changes\n"
        
        # Add recent memory context
        if self.session_manager:
            recent = self.session_manager.get_recent_context(5)
            if recent:
                system_prompt += "\n\nRECENT ACTIONS:\n"
                for entry in recent[-3:]:  # Last 3 actions
                    system_prompt += f"- {entry.action}: {'✓' if entry.context.get('success') else '✗'}\n"
        
        # Check if jail directory is enabled
        agentic_config = self.wrapper.config.get('agentic', {})
        jail_dir = agentic_config.get('jail_directory')
        jail_info = f"\n[bold yellow]Jail Directory: {jail_dir}[/bold yellow]" if jail_dir else "\n[dim]No jail directory - operations allowed in current directory[/dim]"
        
        self.wrapper.console.print(Panel.fit(
            "[bold cyan]AI Agent CLI Wrapper - Agentic Mode[/bold cyan]\n"
            f"Provider: [green]{self.wrapper.config.get('llm', {}).get('provider', 'unknown')}[/green]\n"
            f"Model: [green]{self.wrapper.config.get('llm', {}).get('model', 'unknown')}[/green]\n"
            "[yellow]The AI can now create files, edit files, and execute commands![/yellow]"
            f"{jail_info}\n"
            "Type 'exit' or 'quit' to end the session",
            border_style="cyan"
        ))
        
        messages = [{"role": "system", "content": system_prompt}]
        
        if initial_prompt:
            messages.append({"role": "user", "content": initial_prompt})
        
        while True:
            try:
                if not initial_prompt:
                    user_input = Prompt.ask("\n[bold cyan]You[/bold cyan]")
                    
                    if user_input.lower() in ['exit', 'quit', 'q']:
                        self.wrapper.console.print("[yellow]Goodbye![/yellow]")
                        break
                    
                    messages.append({"role": "user", "content": user_input})
                else:
                    initial_prompt = None  # Only use once
                
                # Get AI response
                with self.wrapper.console.status("[bold green]Thinking...[/bold green]"):
                    response = self.wrapper.chat(messages)
                
                # Display response
                self.wrapper.console.print(f"\n[bold green]Assistant:[/bold green]")
                self.wrapper.console.print(Markdown(response))
                
                # Save message to session
                if self.session_manager:
                    self.session_manager.save_message("assistant", response)
                
                # Check for actions (support multiple actions)
                action = self.parse_action(response)
                action_results = []
                
                if action:
                    # Handle multiple actions if available
                    all_actions = action.get('all_actions', [action])
                    
                    for act in all_actions:
                        if isinstance(act, dict):
                            act_type = act.get('type', action['type'])
                            act_target = act.get('target', action['target'])
                            self.wrapper.console.print(f"\n[bold yellow]Action: {act_type} → {act_target}[/bold yellow]")
                            
                            success, result = self.execute_action(act if isinstance(act, dict) and 'type' in act else action)
                            action_results.append(f"{act_type}: {'✓' if success else '✗'} {result[:100]}")
                            
                            if success:
                                self.wrapper.console.print(f"[green]✓ Action completed[/green]")
                                if result and len(result) < 500:
                                    self.wrapper.console.print(f"[dim]{result}[/dim]")
                            else:
                                self.wrapper.console.print(f"[red]✗ Action failed: {result[:200]}[/red]")
                    
                    # Add all action results to conversation
                    results_summary = "\n".join(action_results)
                    messages.append({
                        "role": "assistant",
                        "content": response + f"\n\n[Action Results:\n{results_summary}]"
                    })
                else:
                    messages.append({"role": "assistant", "content": response})
                
                # Save user message if session manager available
                if self.session_manager and not initial_prompt:
                    self.session_manager.save_message("user", user_input if 'user_input' in locals() else "")
                
            except KeyboardInterrupt:
                self.wrapper.console.print("\n[yellow]Interrupted. Type 'exit' to quit.[/yellow]")
            except Exception as e:
                self.wrapper.console.print(f"[red]Error: {e}[/red]")
                logger.exception("Error in agentic chat")


class AgentWrapper:
    """Main wrapper class for AI agents."""
    
    def __init__(self, config_path: str = None):
        """Initialize the agent wrapper with configuration."""
        self.config_path = config_path or self._get_default_config_path()
        self.config = self._load_config()
        self.provider = self._initialize_provider()
        self.console = Console()
        self.agentic_mode = AgenticMode(self)
    
    def _get_default_config_path(self) -> str:
        """Get the default config file path."""
        # Check current directory first
        local_config = Path('agent_config.yaml')
        if local_config.exists():
            return str(local_config)
        
        # Check user config directory
        config_dir = Path.home() / '.ai-agent-cli'
        config_dir.mkdir(exist_ok=True)
        return str(config_dir / 'config.yaml')
    
    def _load_config(self) -> Dict[str, Any]:
        """Load configuration from file."""
        config_path = Path(self.config_path)
        
        if not config_path.exists():
            self.console.print(f"[yellow]Config file not found: {self.config_path}[/yellow]")
            self.console.print("[cyan]Creating default config file...[/cyan]")
            self._create_default_config()
        
        with open(config_path, 'r') as f:
            if config_path.suffix in ['.yaml', '.yml']:
                return yaml.safe_load(f) or {}
            else:
                return json.load(f)
    
    def _create_default_config(self):
        """Create a default configuration file."""
        default_config = {
            'llm': {
                'provider': 'openai',
                'api_key': '',
                'model': 'gpt-3.5-turbo',
                'temperature': 0.7,
                'max_tokens': 1000
            },
            'providers': {
                'openai': {
                    'api_key': '',
                    'model': 'gpt-3.5-turbo',
                    'temperature': 0.7,
                    'max_tokens': 1000
                },
                'anthropic': {
                    'api_key': '',
                    'model': 'claude-3-sonnet-20240229',
                    'temperature': 0.7,
                    'max_tokens': 1000
                },
                'google': {
                    'api_key': '',
                    'model': 'gemini-pro',
                    'temperature': 0.7,
                    'max_tokens': 1000
                },
                'mistral': {
                    'api_key': '',
                    'model': 'mistral-medium',
                    'temperature': 0.7,
                    'max_tokens': 1000
                },
                'cohere': {
                    'api_key': '',
                    'model': 'command',
                    'temperature': 0.7,
                    'max_tokens': 1000
                },
                'grok': {
                    'api_key': '',
                    'model': 'grok-beta',
                    'temperature': 0.7,
                    'max_tokens': 1000
                }
            },
            'agentic': {
                'require_confirmation': True,
                'jail_directory': ''
            }
        }
        
        config_path = Path(self.config_path)
        config_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(config_path, 'w') as f:
            yaml.dump(default_config, f, default_flow_style=False, sort_keys=False)
        
        self.console.print(f"[green]Created default config at: {self.config_path}[/green]")
        self.console.print("[yellow]Please edit the config file to add your API keys.[/yellow]")
    
    def save_config(self):
        """Save the current configuration to file."""
        try:
            config_path = Path(self.config_path)
            config_path.parent.mkdir(parents=True, exist_ok=True)
            
            with open(config_path, 'w') as f:
                yaml.dump(self.config, f, default_flow_style=False, sort_keys=False)
            
            return True
        except Exception as e:
            self.console.print(f"[red]Error saving config: {e}[/red]")
            return False
    
    def set_api_key(self, provider: str, api_key: str, save: bool = True) -> bool:
        """Set API key for a provider."""
        if provider not in LLMProviderFactory.PROVIDERS:
            self.console.print(f"[red]Unknown provider: {provider}[/red]")
            return False
        
        # Initialize providers dict if needed
        if 'providers' not in self.config:
            self.config['providers'] = {}
        if provider not in self.config['providers']:
            self.config['providers'][provider] = {}
        
        # Set the API key
        self.config['providers'][provider]['api_key'] = api_key
        
        # If this is the current provider, also update main llm config
        if self.config.get('llm', {}).get('provider') == provider:
            if 'llm' not in self.config:
                self.config['llm'] = {}
            self.config['llm']['api_key'] = api_key
        
        if save:
            if self.save_config():
                self.console.print(f"[green]✓ API key set for {provider} and saved to config[/green]")
                return True
            else:
                return False
        else:
            self.console.print(f"[green]✓ API key set for {provider}[/green]")
            return True
    
    def set_default_provider(self, provider: str, save: bool = True) -> bool:
        """Set default provider."""
        if provider not in LLMProviderFactory.PROVIDERS:
            self.console.print(f"[red]Unknown provider: {provider}[/red]")
            return False
        
        if 'llm' not in self.config:
            self.config['llm'] = {}
        
        self.config['llm']['provider'] = provider
        
        # Use provider's default model if model not set
        if 'model' not in self.config['llm']:
            default_models = {
                'openai': 'gpt-3.5-turbo',
                'anthropic': 'claude-3-sonnet-20240229',
                'google': 'gemini-pro',
                'mistral': 'mistral-medium',
                'cohere': 'command',
                'grok': 'grok-beta'
            }
            self.config['llm']['model'] = default_models.get(provider, 'gpt-3.5-turbo')
        
        if save:
            if self.save_config():
                self.console.print(f"[green]✓ Default provider set to {provider} and saved to config[/green]")
                return True
            else:
                return False
        else:
            self.console.print(f"[green]✓ Default provider set to {provider}[/green]")
            return True
    
    def set_default_model(self, model: str, save: bool = True) -> bool:
        """Set default model."""
        if 'llm' not in self.config:
            self.config['llm'] = {}
        
        self.config['llm']['model'] = model
        
        if save:
            if self.save_config():
                self.console.print(f"[green]✓ Default model set to {model} and saved to config[/green]")
                return True
            else:
                return False
        else:
            self.console.print(f"[green]✓ Default model set to {model}[/green]")
            return True
    
    def _initialize_provider(self) -> LLMProvider:
        """Initialize the LLM provider from config."""
        llm_config = self.config.get('llm', {})
        provider_name = llm_config.get('provider', 'openai')
        
        # Get provider-specific config
        providers_config = self.config.get('providers', {})
        provider_config = providers_config.get(provider_name, {})
        
        # Merge with main llm config (provider config takes precedence)
        merged_config = {**llm_config, **provider_config}
        
        try:
            return LLMProviderFactory.create(provider_name, merged_config)
        except Exception as e:
            self.console.print(f"[red]Error initializing provider '{provider_name}': {e}[/red]")
            raise
    
    def generate(self, prompt: str, **kwargs) -> str:
        """Generate a response from the LLM."""
        try:
            return self.provider.generate(prompt, **kwargs)
        except Exception as e:
            logger.error(f"Error generating response: {e}")
            raise
    
    def chat(self, messages: List[Dict[str, str]], **kwargs) -> str:
        """Chat with the LLM using message history."""
        try:
            return self.provider.chat(messages, **kwargs)
        except Exception as e:
            logger.error(f"Error in chat: {e}")
            raise
    
    def interactive_chat(self):
        """Start an interactive chat session."""
        self.console.print(Panel.fit(
            "[bold cyan]AI Agent CLI Wrapper - Interactive Chat[/bold cyan]\n"
            f"Provider: [green]{self.config.get('llm', {}).get('provider', 'unknown')}[/green]\n"
            f"Model: [green]{self.config.get('llm', {}).get('model', 'unknown')}[/green]\n"
            "Type 'exit' or 'quit' to end the session",
            border_style="cyan"
        ))
        
        messages = []
        system_prompt = self.config.get('system_prompt', 'You are a helpful AI assistant.')
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        
        while True:
            try:
                user_input = Prompt.ask("\n[bold cyan]You[/bold cyan]")
                
                if user_input.lower() in ['exit', 'quit', 'q']:
                    self.console.print("[yellow]Goodbye![/yellow]")
                    break
                
                messages.append({"role": "user", "content": user_input})
                
                with self.console.status("[bold green]Thinking...[/bold green]"):
                    response = self.chat(messages)
                
                messages.append({"role": "assistant", "content": response})
                self.console.print(f"[bold green]Assistant:[/bold green] {response}")
                
            except KeyboardInterrupt:
                self.console.print("\n[yellow]Interrupted. Type 'exit' to quit.[/yellow]")
            except Exception as e:
                self.console.print(f"[red]Error: {e}[/red]")
    
    def list_providers(self):
        """List all available LLM providers."""
        table = Table(title="Available LLM Providers")
        table.add_column("Provider", style="cyan")
        table.add_column("Status", style="green")
        table.add_column("Description")
        
        for provider_name in LLMProviderFactory.PROVIDERS.keys():
            try:
                # Check if provider is configured
                providers_config = self.config.get('providers', {})
                provider_config = providers_config.get(provider_name, {})
                
                # Special handling for Grok (supports both XAI_API_KEY and GROK_API_KEY)
                if provider_name in ['grok', 'xai']:
                    api_key = (provider_config.get('api_key') or 
                              os.getenv('XAI_API_KEY') or 
                              os.getenv('GROK_API_KEY'))
                else:
                    api_key = provider_config.get('api_key') or os.getenv(f'{provider_name.upper()}_API_KEY')
                
                status = "✓ Configured" if api_key else "✗ Not configured"
                description = {
                    'openai': 'OpenAI GPT models (GPT-3.5, GPT-4)',
                    'anthropic': 'Anthropic Claude models',
                    'google': 'Google Gemini models',
                    'mistral': 'Mistral AI models',
                    'cohere': 'Cohere Command models',
                    'grok': 'xAI Grok models (Beta, Grok-2/3/4, Grok Code, Fast/Slow variants)',
                    'xai': 'xAI Grok models (alias for grok)'
                }.get(provider_name, '')
                
                table.add_row(provider_name, status, description)
            except Exception as e:
                table.add_row(provider_name, f"Error: {e}", "")
        
        self.console.print(table)


def run_configuration_wizard(config_path: str = None):
    """Interactive configuration wizard."""
    console = Console()
    
    console.print(Panel.fit(
        "[bold cyan]AI Agent CLI Wrapper - Configuration Wizard[/bold cyan]\n"
        "Let's set up your configuration step by step",
        border_style="cyan"
    ))
    
    # Determine config path
    if config_path:
        config_file = Path(config_path)
    else:
        local_config = Path('agent_config.yaml')
        if local_config.exists():
            config_file = local_config
        else:
            config_dir = Path.home() / '.ai-agent-cli'
            config_dir.mkdir(parents=True, exist_ok=True)
            config_file = config_dir / 'config.yaml'
    
    # Load existing config or create new
    if config_file.exists():
        with open(config_file, 'r') as f:
            config = yaml.safe_load(f) or {}
        console.print(f"[green]Loaded existing config: {config_file}[/green]")
    else:
        config = {
            'llm': {'provider': 'openai', 'api_key': '', 'model': 'gpt-3.5-turbo', 'temperature': 0.7, 'max_tokens': 1000},
            'providers': {},
            'agentic': {'require_confirmation': True, 'jail_directory': ''}
        }
        console.print(f"[yellow]Creating new config: {config_file}[/yellow]")
    
    # Initialize providers structure
    if 'providers' not in config:
        config['providers'] = {}
    
    # Step 1: Choose default provider
    console.print("\n[bold cyan]Step 1: Choose Default Provider[/bold cyan]")
    provider_options = ['openai', 'anthropic', 'google', 'mistral', 'cohere', 'grok']
    provider_table = Table(show_header=False, box=None)
    for i, provider in enumerate(provider_options, 1):
        provider_table.add_row(f"{i}. {provider}")
    console.print(provider_table)
    
    provider_choice = Prompt.ask("Select provider (1-6)", default="1")
    try:
        provider_idx = int(provider_choice) - 1
        if 0 <= provider_idx < len(provider_options):
            selected_provider = provider_options[provider_idx]
        else:
            selected_provider = 'openai'
    except ValueError:
        selected_provider = 'openai'
    
    if 'llm' not in config:
        config['llm'] = {}
    config['llm']['provider'] = selected_provider
    console.print(f"[green]✓ Default provider set to: {selected_provider}[/green]")
    
    # Step 2: Set API key for default provider
    console.print(f"\n[bold cyan]Step 2: Set API Key for {selected_provider}[/bold cyan]")
    api_key = Prompt.ask(
        f"Enter {selected_provider} API key",
        default="",
        password=True
    )
    
    if api_key:
        if selected_provider not in config['providers']:
            config['providers'][selected_provider] = {}
        config['providers'][selected_provider]['api_key'] = api_key
        config['llm']['api_key'] = api_key
        console.print(f"[green]✓ API key set for {selected_provider}[/green]")
    else:
        console.print("[yellow]Skipping API key (you can set it later)[/yellow]")
    
    # Step 3: Set default model
    console.print(f"\n[bold cyan]Step 3: Choose Default Model[/bold cyan]")
    default_models = {
        'openai': 'gpt-3.5-turbo',
        'anthropic': 'claude-3-sonnet-20240229',
        'google': 'gemini-pro',
        'mistral': 'mistral-medium',
        'cohere': 'command',
        'grok': 'grok-beta'
    }
    default_model = default_models.get(selected_provider, 'gpt-3.5-turbo')
    model = Prompt.ask(f"Enter model name", default=default_model)
    config['llm']['model'] = model
    console.print(f"[green]✓ Default model set to: {model}[/green]")
    
    # Step 4: Optional - Set additional provider keys
    console.print(f"\n[bold cyan]Step 4: Additional Provider Keys (Optional)[/bold cyan]")
    if Confirm.ask("Do you want to configure additional providers?", default=False):
        for provider in provider_options:
            if provider == selected_provider:
                continue
            if Confirm.ask(f"Set API key for {provider}?", default=False):
                key = Prompt.ask(f"Enter {provider} API key", default="", password=True)
                if key:
                    if provider not in config['providers']:
                        config['providers'][provider] = {}
                    config['providers'][provider]['api_key'] = key
                    console.print(f"[green]✓ API key set for {provider}[/green]")
    
    # Step 5: Agentic mode settings
    console.print(f"\n[bold cyan]Step 5: Agentic Mode Settings (Optional)[/bold cyan]")
    if Confirm.ask("Configure agentic mode settings?", default=False):
        if 'agentic' not in config:
            config['agentic'] = {}
        
        config['agentic']['require_confirmation'] = Confirm.ask(
            "Require confirmation for dangerous commands?",
            default=True
        )
        
        jail_dir = Prompt.ask(
            "Jail directory (restrict file operations to this folder)",
            default=""
        )
        if jail_dir:
            config['agentic']['jail_directory'] = jail_dir
            console.print(f"[green]✓ Jail directory set to: {jail_dir}[/green]")
    
    # Save configuration
    config_file.parent.mkdir(parents=True, exist_ok=True)
    with open(config_file, 'w') as f:
        yaml.dump(config, f, default_flow_style=False, sort_keys=False)
    
    console.print(f"\n[bold green]✓ Configuration saved to: {config_file}[/bold green]")
    console.print("\n[cyan]You can now use the tool! Try:[/cyan]")
    console.print(f"  [bold]python agent_wrapper.py --interactive[/bold]")
    console.print(f"  [bold]python agent_wrapper.py --agentic --interactive[/bold]\n")


def show_startup_screen(wrapper: 'AgentWrapper' = None):
    """Display a cool startup screen with available functions."""
    console = Console()
    
    # ASCII Art Banner
    banner = """
    ╔═══════════════════════════════════════════════════════════════╗
    ║                                                               ║
    ║     █████╗ ██╗     ██████╗ ███████╗███╗   ██╗████████╗        ║
    ║    ██╔══██╗██║     ██╔══██╗██╔════╝████╗  ██║╚══██╔══╝        ║
    ║    ███████║██║     ██████╔╝█████╗  ██╔██╗ ██║   ██║           ║
    ║    ██╔══██║██║     ██╔══██╗██╔══╝  ██║╚██╗██║   ██║           ║
    ║    ██║  ██║███████╗██████╔╝███████╗██║ ╚████║   ██║           ║
    ║    ╚═╝  ╚═╝╚══════╝╚═════╝ ╚══════╝╚═╝  ╚═══╝   ╚═╝           ║
    ║                                                               ║
    ║           CLI Wrapper - Agentic AI Assistant                 ║
    ║                                                               ║
    ╚═══════════════════════════════════════════════════════════════╝
    """
    
    # Main banner panel
    console.print("\n")
    console.print(Panel(
        Align.center(Text(banner, style="bold cyan")),
        border_style="cyan",
        box=DOUBLE,
        padding=(1, 2)
    ))
    
    # Provider info if available
    if wrapper:
        provider = wrapper.config.get('llm', {}).get('provider', 'not set')
        model = wrapper.config.get('llm', {}).get('model', 'not set')
        console.print(f"\n[bold cyan]Current Provider:[/bold cyan] [green]{provider}[/green] | [bold cyan]Model:[/bold cyan] [green]{model}[/green]\n")
    
    # Quick commands table
    commands_table = Table(show_header=True, header_style="bold magenta", box=ROUNDED)
    commands_table.add_column("Command", style="cyan", width=25)
    commands_table.add_column("Description", style="white", width=50)
    commands_table.add_column("Example", style="dim", width=35)
    
    commands_table.add_row(
        "[bold]--interactive, -i[/bold]",
        "Start interactive chat session",
        "[dim]python agent_wrapper.py -i[/dim]"
    )
    commands_table.add_row(
        "[bold]--agentic, -a[/bold]",
        "Enable agentic mode (file ops)",
        "[dim]python agent_wrapper.py -a -i[/dim]"
    )
    commands_table.add_row(
        "[bold]--prompt[/bold]",
        "Single prompt (non-interactive)",
        "[dim]python agent_wrapper.py --prompt 'Hello'[/dim]"
    )
    commands_table.add_row(
        "[bold]--provider, -p[/bold]",
        "Switch LLM provider",
        "[dim]python agent_wrapper.py -p grok -i[/dim]"
    )
    commands_table.add_row(
        "[bold]--model, -m[/bold]",
        "Override model",
        "[dim]python agent_wrapper.py -m gpt-4 -i[/dim]"
    )
    commands_table.add_row(
        "[bold]--jail-dir[/bold]",
        "Restrict to directory",
        "[dim]python agent_wrapper.py -a --jail-dir ./workspace[/dim]"
    )
    commands_table.add_row(
        "[bold]--stats[/bold]",
        "Show usage statistics",
        "[dim]python agent_wrapper.py --stats[/dim]"
    )
    commands_table.add_row(
        "[bold]--list-providers[/bold]",
        "List all providers",
        "[dim]python agent_wrapper.py --list-providers[/dim]"
    )
    commands_table.add_row(
        "[bold]--configure[/bold]",
        "Interactive config wizard",
        "[dim]python agent_wrapper.py --configure[/dim]"
    )
    commands_table.add_row(
        "[bold]--set-api-key[/bold]",
        "Set API key (saves to config)",
        "[dim]python agent_wrapper.py --set-api-key sk-xxx[/dim]"
    )
    
    # Agentic actions table
    actions_table = Table(show_header=True, header_style="bold yellow", box=ROUNDED, title="🤖 Agentic Mode Actions")
    actions_table.add_column("Action", style="yellow", width=20)
    actions_table.add_column("Description", style="white", width=60)
    
    actions_table.add_row("CREATE_FILE", "Create new files with content")
    actions_table.add_row("EDIT_FILE", "Edit existing files (replace/append/prepend)")
    actions_table.add_row("DELETE_FILE", "Delete files (with confirmation)")
    actions_table.add_row("READ_FILE", "Read file contents")
    actions_table.add_row("EXECUTE", "Run shell commands")
    actions_table.add_row("EXECUTE_CODE", "Execute Python/Node.js code")
    actions_table.add_row("SEARCH_FILES", "Search for files by pattern")
    actions_table.add_row("GIT_COMMIT", "Commit changes to git")
    
    # Providers table
    providers_table = Table(show_header=True, header_style="bold green", box=ROUNDED, title="🔄 Supported Providers")
    providers_table.add_column("Provider", style="green", width=15)
    providers_table.add_column("Status", style="white", width=15)
    
    if wrapper:
        providers_config = wrapper.config.get('providers', {})
        for provider_name in ['openai', 'anthropic', 'google', 'mistral', 'cohere', 'grok']:
            provider_config = providers_config.get(provider_name, {})
            api_key = provider_config.get('api_key') or os.getenv(f'{provider_name.upper()}_API_KEY') or os.getenv('XAI_API_KEY' if provider_name == 'grok' else '')
            status = "✓ Ready" if api_key else "○ Not configured"
            style = "green" if api_key else "dim"
            providers_table.add_row(provider_name, f"[{style}]{status}[/{style}]")
    else:
        for provider in ['openai', 'anthropic', 'google', 'mistral', 'cohere', 'grok']:
            providers_table.add_row(provider, "[dim]○ Check config[/dim]")
    
    # Display in columns
    console.print("\n")
    console.print(Panel(
        commands_table,
        title="[bold cyan]📋 Available Commands[/bold cyan]",
        border_style="cyan",
        box=ROUNDED
    ))
    
    console.print("\n")
    
    # Two column layout for actions and providers
    left_panel = Panel(
        actions_table,
        border_style="yellow",
        box=ROUNDED
    )
    right_panel = Panel(
        providers_table,
        border_style="green",
        box=ROUNDED
    )
    
    console.print(Columns([left_panel, right_panel], equal=True, expand=True))
    
    # Quick tips
    tips = [
        "[bold]💡 Tip:[/bold] Use [cyan]--agentic[/cyan] mode to let AI create/edit files",
        "[bold]💡 Tip:[/bold] Set [cyan]jail_directory[/cyan] in config for security",
        "[bold]💡 Tip:[/bold] Use [cyan]--stats[/cyan] to monitor API costs",
        "[bold]💡 Tip:[/bold] Switch providers with [cyan]--provider[/cyan] flag"
    ]
    
    console.print("\n")
    console.print(Panel(
        "\n".join(tips),
        title="[bold magenta]💡 Quick Tips[/bold magenta]",
        border_style="magenta",
        box=ROUNDED
    ))
    
    console.print("\n")
    console.print("[dim]Type [bold]python agent_wrapper.py --help[/bold] for full documentation[/dim]")
    console.print("[dim]Press [bold]Ctrl+C[/bold] at any time to exit[/dim]\n")


def main():
    """Main CLI entry point."""
    parser = argparse.ArgumentParser(
        description='AI Agent CLI Wrapper - Make any AI agent CLI-compatible with configurable LLM selection',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  %(prog)s --interactive
  %(prog)s --agentic --prompt "Create a Python script"
  %(prog)s --provider grok --model grok-4 --interactive
  %(prog)s --agentic --jail-dir ./workspace --interactive
        """
    )
    parser.add_argument(
        '--config', '-c',
        type=str,
        help='Path to configuration file (default: agent_config.yaml or ~/.ai-agent-cli/config.yaml)'
    )
    parser.add_argument(
        '--provider', '-p',
        type=str,
        help='Override LLM provider from config'
    )
    parser.add_argument(
        '--model', '-m',
        type=str,
        help='Override LLM model from config'
    )
    parser.add_argument(
        '--prompt',
        type=str,
        help='Single prompt to process (non-interactive mode)'
    )
    parser.add_argument(
        '--interactive', '-i',
        action='store_true',
        help='Start interactive chat session'
    )
    parser.add_argument(
        '--list-providers',
        action='store_true',
        help='List all available LLM providers'
    )
    parser.add_argument(
        '--temperature', '-t',
        type=float,
        help='Override temperature setting'
    )
    parser.add_argument(
        '--max-tokens',
        type=int,
        help='Override max_tokens setting'
    )
    parser.add_argument(
        '--agentic', '-a',
        action='store_true',
        help='Enable agentic mode (AI can create files and execute commands)'
    )
    parser.add_argument(
        '--no-confirm',
        action='store_true',
        help='Disable confirmation prompts for dangerous commands (use with caution)'
    )
    parser.add_argument(
        '--stats',
        action='store_true',
        help='Show usage statistics and cost tracking'
    )
    parser.add_argument(
        '--session',
        type=str,
        help='Load a specific session by name or path'
    )
    parser.add_argument(
        '--no-session',
        action='store_true',
        help='Disable session management'
    )
    parser.add_argument(
        '--jail-dir',
        type=str,
        help='Override jail directory from config (restricts file operations to this folder)'
    )
    parser.add_argument(
        '--show-startup',
        action='store_true',
        help='Show startup screen with available commands and features'
    )
    
    # Configuration arguments
    parser.add_argument(
        '--set-api-key',
        type=str,
        metavar='KEY',
        help='Set API key for the current provider (saves to config)'
    )
    parser.add_argument(
        '--set-provider-key',
        type=str,
        nargs=2,
        metavar=('PROVIDER', 'KEY'),
        help='Set API key for a specific provider (e.g., --set-provider-key openai sk-xxx)'
    )
    parser.add_argument(
        '--set-default-provider',
        type=str,
        help='Set default provider and save to config'
    )
    parser.add_argument(
        '--set-default-model',
        type=str,
        help='Set default model and save to config'
    )
    parser.add_argument(
        '--configure',
        action='store_true',
        help='Interactive configuration wizard'
    )
    
    args = parser.parse_args()
    
    try:
        # Handle interactive configuration wizard first
        if args.configure:
            run_configuration_wizard(args.config)
            return
        
        wrapper = AgentWrapper(config_path=args.config)
        
        # Handle configuration via CLI arguments
        config_changed = False
        
        # Set API key for current provider
        if args.set_api_key:
            current_provider = wrapper.config.get('llm', {}).get('provider', 'openai')
            if wrapper.set_api_key(current_provider, args.set_api_key):
                config_changed = True
                # Reinitialize provider with new key
                wrapper.provider = wrapper._initialize_provider()
        
        # Set API key for specific provider
        if args.set_provider_key:
            provider, api_key = args.set_provider_key
            if wrapper.set_api_key(provider, api_key):
                config_changed = True
                # If this is the current provider, reinitialize
                if wrapper.config.get('llm', {}).get('provider') == provider:
                    wrapper.provider = wrapper._initialize_provider()
        
        # Set default provider
        if args.set_default_provider:
            if wrapper.set_default_provider(args.set_default_provider):
                config_changed = True
                # Reinitialize provider
                wrapper.provider = wrapper._initialize_provider()
        
        # Set default model
        if args.set_default_model:
            if wrapper.set_default_model(args.set_default_model):
                config_changed = True
                # Reinitialize provider if needed
                wrapper.provider = wrapper._initialize_provider()
        
        # If only configuration was done, exit
        if config_changed and not any([
            args.stats,
            args.list_providers,
            args.prompt,
            args.interactive,
            args.agentic,
            args.show_startup
        ]):
            console.print("[green]Configuration updated successfully![/green]")
            return
        
        # Show startup screen if requested or no action specified
        show_startup = args.show_startup or not any([
            args.stats,
            args.list_providers,
            args.prompt,
            args.interactive,
            args.agentic
        ])
        
        if show_startup:
            show_startup_screen(wrapper)
            if not args.show_startup:
                console.print("[yellow]No action specified. Use --help to see available options.[/yellow]")
                console.print("[dim]Quick start: [bold]python agent_wrapper.py --interactive[/bold][/dim]\n")
            return
        
        # Show stats if requested
        if args.stats:
            if ENHANCED_FEATURES_AVAILABLE and wrapper.agentic_mode.cost_tracker:
                stats = wrapper.agentic_mode.cost_tracker.get_summary()
                console.print(Panel.fit(
                    f"[bold cyan]Usage Statistics[/bold cyan]\n\n"
                    f"Total Requests: [green]{stats['total_requests']}[/green]\n"
                    f"Total Tokens: [green]{stats['total_tokens']:,}[/green]\n"
                    f"Total Cost: [yellow]${stats['total_cost']:.4f}[/yellow]\n"
                    f"Avg Cost/Request: [yellow]${stats['avg_cost_per_request']:.4f}[/yellow]",
                    border_style="cyan"
                ))
            else:
                console.print("[yellow]Cost tracking not available. Enhanced features not loaded.[/yellow]")
            return
        
        if args.list_providers:
            wrapper.list_providers()
            return
        
        # Load session if specified
        if args.session and ENHANCED_FEATURES_AVAILABLE:
            try:
                wrapper.agentic_mode.session_manager.load_session(args.session)
                console.print(f"[green]Loaded session: {args.session}[/green]")
            except Exception as e:
                console.print(f"[red]Error loading session: {e}[/red]")
        
        # Disable session if requested
        if args.no_session and ENHANCED_FEATURES_AVAILABLE:
            wrapper.config.setdefault('agentic', {})['auto_session'] = False
            wrapper.agentic_mode.session_manager = None
        
        # Override provider if specified
        if args.provider:
            if 'llm' not in wrapper.config:
                wrapper.config['llm'] = {}
            wrapper.config['llm']['provider'] = args.provider
            wrapper.provider = wrapper._initialize_provider()
        
        # Override model if specified
        if args.model:
            if 'llm' not in wrapper.config:
                wrapper.config['llm'] = {}
            wrapper.config['llm']['model'] = args.model
        
        # Configure agentic mode settings
        if 'agentic' not in wrapper.config:
            wrapper.config['agentic'] = {}
        if args.no_confirm:
            wrapper.config['agentic']['require_confirmation'] = False
            wrapper.agentic_mode.command_executor.require_confirmation = False
        
        # Override jail directory if specified via CLI
        if args.jail_dir:
            wrapper.config['agentic']['jail_directory'] = args.jail_dir
            # Reinitialize file manager and command executor with new jail
            wrapper.agentic_mode.file_manager = FileManager(wrapper.console, jail_dir=args.jail_dir)
            wrapper.agentic_mode.command_executor = CommandExecutor(
                wrapper.console,
                require_confirmation=wrapper.config['agentic'].get('require_confirmation', True),
                jail_dir=args.jail_dir
            )
            wrapper.console.print(f"[cyan]Jail directory set to: {args.jail_dir}[/cyan]")
        
        # Agentic mode
        if args.agentic:
            if args.prompt:
                # Single prompt in agentic mode
                wrapper.agentic_mode.agentic_chat(initial_prompt=args.prompt)
            else:
                # Interactive agentic mode
                wrapper.agentic_mode.agentic_chat()
            return
        
        # Single prompt mode (non-agentic)
        if args.prompt:
            kwargs = {}
            if args.temperature:
                kwargs['temperature'] = args.temperature
            if args.max_tokens:
                kwargs['max_tokens'] = args.max_tokens
            
            response = wrapper.generate(args.prompt, **kwargs)
            wrapper.console.print(response)
            return
        
        # Interactive mode (default, non-agentic)
        if args.interactive or not args.prompt:
            wrapper.interactive_chat()
    
    except KeyboardInterrupt:
        Console().print("\n[yellow]Interrupted by user[/yellow]")
        sys.exit(0)
    except Exception as e:
        Console().print(f"[red]Error: {e}[/red]")
        logger.exception("Fatal error")
        sys.exit(1)


if __name__ == '__main__':
    main()

