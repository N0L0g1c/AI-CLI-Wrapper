#!/usr/bin/env python3
"""
Enhanced features for the AI Agent CLI Wrapper
Includes: function calling, streaming, memory, project awareness, code execution, etc.
"""

import os
import sys
import json
import yaml
import time
import hashlib
import pickle
from datetime import datetime
from typing import Dict, Any, Optional, List, Tuple, Iterator, Callable
from pathlib import Path
from dataclasses import dataclass, asdict
from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn
from rich.live import Live
from rich.panel import Panel
from rich.table import Table
import subprocess
import re
import ast
import tempfile

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


@dataclass
class Action:
    """Represents an action to be executed."""
    type: str
    target: str
    content: Optional[str] = None
    parameters: Optional[Dict[str, Any]] = None
    metadata: Optional[Dict[str, Any]] = None


@dataclass
class MemoryEntry:
    """Represents a memory entry."""
    timestamp: str
    action: str
    result: str
    context: Dict[str, Any]


class SessionManager:
    """Manages conversation sessions and memory."""
    
    def __init__(self, session_dir: Path = None):
        self.session_dir = session_dir or Path.home() / '.ai-agent-cli' / 'sessions'
        self.session_dir.mkdir(parents=True, exist_ok=True)
        self.current_session = None
        self.memory: List[MemoryEntry] = []
    
    def create_session(self, name: str = None) -> str:
        """Create a new session."""
        if name is None:
            name = f"session_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        
        session_path = self.session_dir / f"{name}.json"
        self.current_session = str(session_path)
        
        session_data = {
            'name': name,
            'created_at': datetime.now().isoformat(),
            'messages': [],
            'actions': [],
            'memory': []
        }
        
        with open(session_path, 'w') as f:
            json.dump(session_data, f, indent=2)
        
        return self.current_session
    
    def load_session(self, session_path: str):
        """Load an existing session."""
        path = Path(session_path)
        if not path.exists():
            raise FileNotFoundError(f"Session not found: {session_path}")
        
        with open(path, 'r') as f:
            session_data = json.load(f)
        
        self.current_session = str(path)
        self.memory = [MemoryEntry(**entry) for entry in session_data.get('memory', [])]
        
        return session_data
    
    def save_message(self, role: str, content: str):
        """Save a message to the current session."""
        if not self.current_session:
            self.create_session()
        
        with open(self.current_session, 'r') as f:
            session_data = json.load(f)
        
        session_data['messages'].append({
            'role': role,
            'content': content,
            'timestamp': datetime.now().isoformat()
        })
        
        with open(self.current_session, 'w') as f:
            json.dump(session_data, f, indent=2)
    
    def save_action(self, action: Action, result: str, success: bool):
        """Save an action and its result to memory."""
        memory_entry = MemoryEntry(
            timestamp=datetime.now().isoformat(),
            action=f"{action.type}:{action.target}",
            result=result,
            context={'success': success, 'parameters': action.parameters}
        )
        
        self.memory.append(memory_entry)
        
        if self.current_session:
            with open(self.current_session, 'r') as f:
                session_data = json.load(f)
            
            session_data['actions'].append(asdict(memory_entry))
            session_data['memory'] = [asdict(m) for m in self.memory]
            
            with open(self.current_session, 'w') as f:
                json.dump(session_data, f, indent=2)
    
    def get_recent_context(self, limit: int = 10) -> List[MemoryEntry]:
        """Get recent memory entries for context."""
        return self.memory[-limit:] if len(self.memory) > limit else self.memory


class ProjectAwareness:
    """Provides project context and awareness."""
    
    def __init__(self, work_dir: Path = None, jail_dir: Path = None):
        # Use jail directory if provided, otherwise use work_dir or current directory
        self.work_dir = (jail_dir.resolve() if jail_dir else (work_dir or Path.cwd())).resolve()
        self.project_type = None
        self.dependencies = []
        self.git_info = {}
        self._analyze_project()
    
    def _analyze_project(self):
        """Analyze the current project structure."""
        # Detect project type
        if (self.work_dir / 'package.json').exists():
            self.project_type = 'node'
            self._load_node_dependencies()
        elif (self.work_dir / 'requirements.txt').exists():
            self.project_type = 'python'
            self._load_python_dependencies()
        elif (self.work_dir / 'Cargo.toml').exists():
            self.project_type = 'rust'
        elif (self.work_dir / 'go.mod').exists():
            self.project_type = 'go'
        elif (self.work_dir / 'pom.xml').exists():
            self.project_type = 'java'
        
        # Get git info
        self._load_git_info()
    
    def _load_node_dependencies(self):
        """Load Node.js dependencies."""
        try:
            with open(self.work_dir / 'package.json', 'r') as f:
                package_data = json.load(f)
                deps = package_data.get('dependencies', {})
                dev_deps = package_data.get('devDependencies', {})
                self.dependencies = list(deps.keys()) + list(dev_deps.keys())
        except Exception:
            pass
    
    def _load_python_dependencies(self):
        """Load Python dependencies."""
        try:
            with open(self.work_dir / 'requirements.txt', 'r') as f:
                self.dependencies = [line.strip().split('==')[0] for line in f if line.strip() and not line.startswith('#')]
        except Exception:
            pass
    
    def _load_git_info(self):
        """Load git repository information."""
        try:
            result = subprocess.run(
                ['git', 'rev-parse', '--git-dir'],
                cwd=self.work_dir,
                capture_output=True,
                text=True
            )
            if result.returncode == 0:
                self.git_info['is_git_repo'] = True
                
                # Get current branch
                result = subprocess.run(
                    ['git', 'branch', '--show-current'],
                    cwd=self.work_dir,
                    capture_output=True,
                    text=True
                )
                if result.returncode == 0:
                    self.git_info['branch'] = result.stdout.strip()
                
                # Get uncommitted changes
                result = subprocess.run(
                    ['git', 'status', '--porcelain'],
                    cwd=self.work_dir,
                    capture_output=True,
                    text=True
                )
                if result.returncode == 0:
                    self.git_info['has_changes'] = bool(result.stdout.strip())
        except Exception:
            self.git_info['is_git_repo'] = False
    
    def get_context(self) -> Dict[str, Any]:
        """Get project context for the AI."""
        return {
            'project_type': self.project_type,
            'dependencies': self.dependencies[:20],  # Limit to first 20
            'git_info': self.git_info,
            'work_dir': str(self.work_dir)
        }
    
    def get_file_structure(self, max_depth: int = 2) -> List[str]:
        """Get project file structure."""
        structure = []
        
        def walk_dir(path: Path, depth: int = 0, prefix: str = ""):
            if depth > max_depth:
                return
            
            try:
                items = sorted(path.iterdir(), key=lambda x: (x.is_file(), x.name))
                for i, item in enumerate(items):
                    is_last = i == len(items) - 1
                    current_prefix = "└── " if is_last else "├── "
                    
                    if item.is_dir() and not item.name.startswith('.'):
                        structure.append(f"{prefix}{current_prefix}{item.name}/")
                        next_prefix = prefix + ("    " if is_last else "│   ")
                        walk_dir(item, depth + 1, next_prefix)
                    elif item.is_file() and depth < max_depth:
                        structure.append(f"{prefix}{current_prefix}{item.name}")
            except PermissionError:
                pass
        
        walk_dir(self.work_dir)
        return structure[:50]  # Limit to 50 items


class CodeExecutor:
    """Executes code in various languages (jail-aware)."""
    
    def __init__(self, work_dir: Path = None):
        # work_dir should already be set to jail directory if enabled
        if work_dir:
            self.work_dir = Path(work_dir).resolve()
        else:
            self.work_dir = Path.cwd()
    
    def execute_python(self, code: str, timeout: int = 30) -> Tuple[bool, str, str]:
        """Execute Python code (cross-platform)."""
        try:
            # Validate code first
            try:
                ast.parse(code)
            except SyntaxError as e:
                return False, "", f"Syntax error: {e}"
            
            # Create temp file (cross-platform compatible)
            with tempfile.NamedTemporaryFile(mode='w', suffix='.py', delete=False, encoding='utf-8') as f:
                f.write(code)
                temp_file = Path(f.name)
            
            try:
                # Use sys.executable for cross-platform Python execution
                result = subprocess.run(
                    [sys.executable, str(temp_file)],
                    cwd=str(self.work_dir),
                    capture_output=True,
                    text=True,
                    timeout=timeout,
                    encoding='utf-8',
                    errors='replace'
                )
                
                return result.returncode == 0, result.stdout, result.stderr
            finally:
                # Clean up temp file (works on all platforms)
                try:
                    temp_file.unlink()
                except Exception:
                    pass  # Ignore cleanup errors
        
        except subprocess.TimeoutExpired:
            return False, "", "Code execution timed out"
        except Exception as e:
            return False, "", f"Error executing code: {e}"
    
    def execute_node(self, code: str, timeout: int = 30) -> Tuple[bool, str, str]:
        """Execute Node.js code (cross-platform)."""
        try:
            # Check if node is available
            try:
                subprocess.run(['node', '--version'], capture_output=True, check=True, timeout=5)
            except (subprocess.CalledProcessError, FileNotFoundError, subprocess.TimeoutExpired):
                return False, "", "Node.js not found. Please install Node.js to use this feature."
            
            with tempfile.NamedTemporaryFile(mode='w', suffix='.js', delete=False, encoding='utf-8') as f:
                f.write(code)
                temp_file = Path(f.name)
            
            try:
                # Node.js command works the same on Windows and Linux
                result = subprocess.run(
                    ['node', str(temp_file)],
                    cwd=str(self.work_dir),
                    capture_output=True,
                    text=True,
                    timeout=timeout,
                    encoding='utf-8',
                    errors='replace'
                )
                
                return result.returncode == 0, result.stdout, result.stderr
            finally:
                try:
                    temp_file.unlink()
                except Exception:
                    pass
        
        except subprocess.TimeoutExpired:
            return False, "", "Code execution timed out"
        except Exception as e:
            return False, "", f"Error executing code: {e}"
    
    def execute_shell(self, command: str, timeout: int = 30) -> Tuple[bool, str, str]:
        """Execute shell command (cross-platform)."""
        try:
            result = subprocess.run(
                command,
                shell=True,
                cwd=str(self.work_dir),
                capture_output=True,
                text=True,
                timeout=timeout,
                encoding='utf-8',
                errors='replace'
            )
            
            return result.returncode == 0, result.stdout, result.stderr
        except subprocess.TimeoutExpired:
            return False, "", "Command timed out"
        except Exception as e:
            return False, "", f"Error executing command: {e}"


class CostTracker:
    """Tracks API usage and costs."""
    
    # Approximate costs per 1K tokens (as of 2024)
    COSTS = {
        'openai': {
            'gpt-4': {'input': 0.03, 'output': 0.06},
            'gpt-4-turbo': {'input': 0.01, 'output': 0.03},
            'gpt-3.5-turbo': {'input': 0.0005, 'output': 0.0015},
        },
        'anthropic': {
            'claude-3-opus': {'input': 0.015, 'output': 0.075},
            'claude-3-sonnet': {'input': 0.003, 'output': 0.015},
            'claude-3-haiku': {'input': 0.00025, 'output': 0.00125},
        }
    }
    
    def __init__(self, stats_file: Path = None):
        self.stats_file = stats_file or Path.home() / '.ai-agent-cli' / 'usage_stats.json'
        self.stats_file.parent.mkdir(parents=True, exist_ok=True)
        self.stats = self._load_stats()
    
    def _load_stats(self) -> Dict[str, Any]:
        """Load usage statistics."""
        if self.stats_file.exists():
            try:
                with open(self.stats_file, 'r') as f:
                    return json.load(f)
            except Exception:
                pass
        
        return {
            'total_requests': 0,
            'total_tokens_input': 0,
            'total_tokens_output': 0,
            'total_cost': 0.0,
            'by_provider': {},
            'by_model': {}
        }
    
    def record_usage(self, provider: str, model: str, input_tokens: int, output_tokens: int):
        """Record API usage."""
        self.stats['total_requests'] += 1
        self.stats['total_tokens_input'] += input_tokens
        self.stats['total_tokens_output'] += output_tokens
        
        # Calculate cost
        cost = 0.0
        provider_costs = self.COSTS.get(provider, {})
        model_costs = provider_costs.get(model, {})
        
        if model_costs:
            cost = (input_tokens / 1000 * model_costs.get('input', 0) +
                   output_tokens / 1000 * model_costs.get('output', 0))
        
        self.stats['total_cost'] += cost
        
        # Update by provider
        if provider not in self.stats['by_provider']:
            self.stats['by_provider'][provider] = {
                'requests': 0,
                'tokens_input': 0,
                'tokens_output': 0,
                'cost': 0.0
            }
        
        self.stats['by_provider'][provider]['requests'] += 1
        self.stats['by_provider'][provider]['tokens_input'] += input_tokens
        self.stats['by_provider'][provider]['tokens_output'] += output_tokens
        self.stats['by_provider'][provider]['cost'] += cost
        
        # Update by model
        model_key = f"{provider}:{model}"
        if model_key not in self.stats['by_model']:
            self.stats['by_model'][model_key] = {
                'requests': 0,
                'tokens_input': 0,
                'tokens_output': 0,
                'cost': 0.0
            }
        
        self.stats['by_model'][model_key]['requests'] += 1
        self.stats['by_model'][model_key]['tokens_input'] += input_tokens
        self.stats['by_model'][model_key]['tokens_output'] += output_tokens
        self.stats['by_model'][model_key]['cost'] += cost
        
        self._save_stats()
    
    def _save_stats(self):
        """Save usage statistics."""
        with open(self.stats_file, 'w') as f:
            json.dump(self.stats, f, indent=2)
    
    def get_summary(self) -> Dict[str, Any]:
        """Get usage summary."""
        return {
            'total_requests': self.stats['total_requests'],
            'total_tokens': self.stats['total_tokens_input'] + self.stats['total_tokens_output'],
            'total_cost': round(self.stats['total_cost'], 4),
            'avg_cost_per_request': round(self.stats['total_cost'] / max(self.stats['total_requests'], 1), 4)
        }


class EnhancedActionParser:
    """Enhanced action parser with support for multiple actions and structured formats."""
    
    ACTION_PATTERNS = {
        'CREATE_FILE': [
            r'CREATE_FILE:\s*(.+?)(?:\n|$)',
            r'```CREATE_FILE:\s*(.+?)```',
            r'<action type="CREATE_FILE" target="(.+?)"',
        ],
        'EDIT_FILE': [
            r'EDIT_FILE:\s*(.+?)(?:\n|$)',
            r'```EDIT_FILE:\s*(.+?)```',
            r'<action type="EDIT_FILE" target="(.+?)"',
        ],
        'DELETE_FILE': [
            r'DELETE_FILE:\s*(.+?)(?:\n|$)',
            r'```DELETE_FILE:\s*(.+?)```',
        ],
        'EXECUTE': [
            r'EXECUTE:\s*(.+?)(?:\n|$)',
            r'```EXECUTE:\s*(.+?)```',
            r'<action type="EXECUTE" command="(.+?)"',
        ],
        'READ_FILE': [
            r'READ_FILE:\s*(.+?)(?:\n|$)',
            r'```READ_FILE:\s*(.+?)```',
        ],
        'EXECUTE_CODE': [
            r'EXECUTE_CODE:\s*(.+?)(?:\n|$)',
            r'```EXECUTE_CODE:\s*(.+?)```',
        ],
        'SEARCH_FILES': [
            r'SEARCH_FILES:\s*(.+?)(?:\n|$)',
        ],
        'GIT_COMMIT': [
            r'GIT_COMMIT:\s*(.+?)(?:\n|$)',
        ],
    }
    
    def parse_actions(self, response: str) -> List[Action]:
        """Parse multiple actions from a response."""
        actions = []
        
        # Try JSON format first
        json_match = re.search(r'```json\s*(\[.*?\])\s*```', response, re.DOTALL)
        if json_match:
            try:
                actions_data = json.loads(json_match.group(1))
                for action_data in actions_data:
                    actions.append(Action(**action_data))
                return actions
            except Exception:
                pass
        
        # Parse individual actions
        for action_type, patterns in self.ACTION_PATTERNS.items():
            for pattern in patterns:
                matches = re.finditer(pattern, response, re.IGNORECASE | re.MULTILINE | re.DOTALL)
                for match in matches:
                    target = match.group(1).strip()
                    actions.append(Action(
                        type=action_type,
                        target=target,
                        content=None,
                        metadata={'full_response': response}
                    ))
        
        return actions
    
    def extract_file_content(self, response: str, file_path: str) -> str:
        """Extract file content from response."""
        # Try code blocks first
        code_blocks = re.findall(r'```(?:\w+)?\n(.*?)```', response, re.DOTALL)
        if code_blocks:
            # Find the one closest to the file path mention
            for block in code_blocks:
                if file_path in response[:response.find(block)]:
                    return block.strip()
            return code_blocks[-1].strip()
        
        # Try content after file path
        path_pattern = rf'{re.escape(file_path)}[:\s]+\n(.*?)(?=\n(?:[A-Z_]+:|```|$))'
        match = re.search(path_pattern, response, re.DOTALL)
        if match:
            return match.group(1).strip()
        
        return ""



