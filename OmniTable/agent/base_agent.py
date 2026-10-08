"""
Minimal base Agent, GPTPOOL, and Logger for OmniTable agents.
Avoids importing from src.tools.utils (which requires dataprep).
Provides lightweight replacements for utility functions used by the executor.
"""
import os
import copy
import time
import json
import re
import logging

from openai import OpenAI
from .query_runtime import QueryBudgetExceeded

from ..global_values import (
    KEY_FILE, LLM_NAME, OPENAI_BASE_URL,
    LLM_HYPER_PARAMS, MAX_OUTPUT_LIMIT, MAX_ERR_RAISE_CNT,
    SELF_CORRECTION, debug, cut_log,
)

if OPENAI_BASE_URL is not None:
    os.environ["OPENAI_BASE_URL"] = OPENAI_BASE_URL


# ===================================================================
# Minimal Logger  (mirrors src.tools.logger.Logger)
# ===================================================================
class Logger:
    def __init__(self, name, level=logging.DEBUG, log_file="app.log", root='./'):
        self.logger = logging.getLogger(name)
        self.logger.setLevel(level)
        self.log_file = log_file
        self.formatter = logging.Formatter(
            '---------------------------- %(asctime)s - %(name)s - %(levelname)s '
            '---------------------------- \n%(message)s'
        )
        self.root = root
        os.makedirs(self.root, exist_ok=True)

        self.FIRST_N_LINES = 2
        self.LAST_N_LINES = 10
        self.MAX_LINES = self.FIRST_N_LINES + self.LAST_N_LINES
        self.log_silent = False

        if not self.logger.handlers:
            file_handler = logging.FileHandler(
                os.path.join(self.root, self.log_file), encoding='utf-8'
            )
            file_handler.setLevel(level)
            file_handler.setFormatter(self.formatter)

            console_handler = logging.StreamHandler()
            console_handler.setLevel(level)
            console_handler.setFormatter(self.formatter)

            self.logger.addHandler(file_handler)
            self.logger.addHandler(console_handler)

        self.logger.propagate = False

    def get_logger(self):
        return self.logger

    def cut_last_tbl(self, msg):
        lines = msg.split('\n')
        last_beg, last_end = -1, -1
        for i, line in enumerate(lines):
            if line.strip() == '/*':
                last_beg = i
            if line.strip() == '*/':
                last_end = i
        if last_beg >= last_end:
            return msg
        new_prompt = '\n'.join(lines[:last_beg + 4] + ['......'] + lines[last_end - 1:])
        return new_prompt

    def log_message(self, level='debug', msg='', line_limit=None):
        if line_limit is None:
            line_limit = cut_log
        if not debug or self.log_silent:
            return

        import inspect
        import datetime
        frame = inspect.currentframe().f_back
        filename = os.path.basename(frame.f_code.co_filename)
        func_name = frame.f_code.co_name
        timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
        trace_prefix = f"[{timestamp}] [File: {filename}] [Func: {func_name}]"

        if '[LLM Request]' in msg or '[LLM Response]' in msg:
            args, _, _, values = inspect.getargvalues(frame)
            filtered_args = {}
            for arg in args:
                if arg != 'self':
                    val_str = str(values[arg])
                    if len(val_str) > 100:
                        val_str = val_str[:100] + '...'
                    filtered_args[arg] = val_str
            trace_prefix += f" [Args: {filtered_args}]"
            msg = (
                f"=================================================================\n"
                f"{trace_prefix}\n{msg}\n"
                f"================================================================="
            )

        lines = str(msg).split('\n')
        if line_limit and self.MAX_LINES > 0 and len(lines) > self.MAX_LINES:
            msg = self.cut_last_tbl(msg=str(msg))
            lines = msg.split('\n')
            lines = lines[:self.FIRST_N_LINES] + ['......'] + lines[-self.LAST_N_LINES:]
            msg = '\n'.join(lines)

        if level == 'debug':
            self.logger.debug(msg=msg)
        elif level == 'info':
            self.logger.info(msg)
        elif level == 'warning':
            self.logger.warning(msg)
        elif level == 'error':
            self.logger.error(msg=msg)
        elif level == 'critical':
            self.logger.critical(msg)


# ===================================================================
# Minimal GPTPOOL  (mirrors src.llm.gpt_inference.GPTPOOL)
# No dependency on src.tools.utils -- record_log uses json directly.
# ===================================================================
class GPTPOOL:
    def __init__(
        self,
        key_file=KEY_FILE,
        model="gpt-3.5-turbo-0301",
        temp=LLM_HYPER_PARAMS['temperature'],
        root_dir='./tmp/gpt',
        record_log=False,
        print_key=False,
    ):
        self.key_file = key_file
        self.model = model
        self.temp = temp
        self.client = None
        self.query_runtime = None
        self.root_dir = root_dir
        self.record_log = record_log
        self.log = {}
        if os.path.exists(os.path.join(root_dir, 'log.json')):
            try:
                with open(os.path.join(root_dir, 'log.json'), 'r', encoding='utf-8') as f:
                    self.log = json.load(f)
            except Exception:
                self.log = {}
        self.print_key = print_key
        self.max_retry = 5

        # ---- usage accumulator ----
        self._usage = {
            'prompt_tokens': 0,
            'completion_tokens': 0,
            'total_tokens': 0,
            'llm_calls': 0,
            'llm_total_ms': 0.0,
        }

    def get_usage(self):
        """Return a copy of accumulated token/timing stats."""
        return dict(self._usage)

    def reset_usage(self):
        """Reset accumulated stats to zero."""
        for k in self._usage:
            self._usage[k] = 0

    # -- key management -------------------------------------------------
    def _resolve_key_file(self):
        if not self.key_file:
            raise FileNotFoundError(
                'No API key configured. Set OPENAI_API_KEY in the environment, '
                'or point OMNITABLE_KEY_FILE to a credential file outside this repository.'
            )
        candidates = []
        if os.path.isabs(self.key_file):
            candidates.append(self.key_file)
        else:
            candidates.append(os.path.join(os.getcwd(), self.key_file))
            package_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
            candidates.append(os.path.join(package_root, self.key_file))
        for p in candidates:
            if os.path.exists(p):
                return p
        raise FileNotFoundError(
            f'No such file or directory: {self.key_file}. searched: {candidates}'
        )

    def get_key(self):
        environment_key = os.getenv("OPENAI_API_KEY")
        if environment_key:
            self.cur_key = environment_key
            return environment_key

        key_path = self._resolve_key_file()
        with open(key_path, 'r', encoding='utf-8') as f:
            keys = [x.strip() for x in f.readlines()]
        keys = [x for x in keys if x]
        if len(keys) == 0:
            raise ValueError(f'No valid keys in {key_path}')
        cur_key = copy.deepcopy(keys[0])
        keys = keys[1:] + [cur_key]
        with open(key_path, 'w', encoding='utf-8') as f:
            f.write('\n'.join(keys))
        self.cur_key = cur_key
        return cur_key

    # -- query (identical retry logic) ----------------------------------
    def query(self, ask, get_lower=False):
        last_error = None
        for i in range(self.max_retry):
            try:
                return self._query(ask, get_lower=get_lower)
            except Exception as e:
                last_error = e
                print(f'Error: {e}')
                if isinstance(e, (FileNotFoundError, QueryBudgetExceeded)):
                    raise
                if 'maximum context length' in str(e):
                    raise ValueError('E(GPT): Maximum context length exceeded.')
                if 'You exceeded your current quota' in str(e):
                    print('!!!! Please change the key file !!!!')
                    if i < self.max_retry - 1:
                        time.sleep(60)
                elif 'Content Exists Risk' in str(e):
                    raise ValueError('E(GPT): Content Exists Risk.')
                elif i < self.max_retry - 1:
                    time.sleep(2)
        raise last_error

    def _query(self, ask, post_process=False, get_lower=False):
        key = self.get_key()
        os.environ["OPENAI_API_KEY"] = key
        if self.client is None:
            self.client = OpenAI()
        allowance = MAX_OUTPUT_LIMIT
        if self.query_runtime is not None:
            allowance = self.query_runtime.allowance(cal_tokens(ask), MAX_OUTPUT_LIMIT)
        t0 = time.time()
        completion = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": ask}],
            temperature=self.temp if self.temp != -1 else 1,
            max_tokens=allowance,
        )
        elapsed_ms = (time.time() - t0) * 1000
        # accumulate usage
        self._usage['llm_calls'] += 1
        self._usage['llm_total_ms'] += elapsed_ms
        if hasattr(completion, 'usage') and completion.usage is not None:
            self._usage['prompt_tokens'] += getattr(completion.usage, 'prompt_tokens', 0) or 0
            self._usage['completion_tokens'] += getattr(completion.usage, 'completion_tokens', 0) or 0
            self._usage['total_tokens'] += getattr(completion.usage, 'total_tokens', 0) or 0
        if not getattr(completion, 'usage', None):
            input_tokens = cal_tokens(ask)
            output_tokens = cal_tokens(completion.choices[0].message.content or '')
            self._usage['prompt_tokens'] += input_tokens
            self._usage['completion_tokens'] += output_tokens
            self._usage['total_tokens'] += input_tokens + output_tokens
        if self.query_runtime is not None:
            usage = getattr(completion, 'usage', None)
            observed = getattr(usage, 'total_tokens', None) if usage else None
            text = completion.choices[0].message.content or ''
            self.query_runtime.charge(observed if observed is not None else cal_tokens(ask) + cal_tokens(text))
        ans = completion.choices[0].message.content
        if post_process:
            if get_lower:
                ans = ans.lower().strip().replace('\n', ' ').replace('  ', ' ')
            else:
                ans = ans.strip().replace('\n', ' ').replace('  ', ' ')
        if self.record_log:
            cur_time = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())
            u = completion.usage if hasattr(completion, 'usage') and completion.usage else None
            self.log[cur_time] = {
                'ask': ask, 'ans': ans,
                'elapsed_ms': round(elapsed_ms),
                'input_tokens': getattr(u, 'prompt_tokens', 0) or 0 if u else 0,
                'output_tokens': getattr(u, 'completion_tokens', 0) or 0 if u else 0,
            }
            os.makedirs(self.root_dir, exist_ok=True)
            with open(os.path.join(self.root_dir, 'log.json'), 'w', encoding='utf-8') as f:
                json.dump(self.log, f, ensure_ascii=False, indent=2)
        return ans

    # -- encode (kept for completeness) ---------------------------------
    def encode(self, ask, dim=None):
        last_error = None
        for i in range(self.max_retry):
            try:
                return self._encode(ask, dim)
            except Exception as e:
                last_error = e
                print(f'Error: {e}')
                if isinstance(e, FileNotFoundError):
                    raise
                if i < self.max_retry - 1:
                    time.sleep(2)
        raise last_error

    def _encode(self, ask, dim):
        key = self.get_key()
        os.environ["OPENAI_API_KEY"] = key
        if self.client is None:
            self.client = OpenAI()
        response = self.client.embeddings.create(
            input=ask,
            model=self.model,
            dimensions=dim if 'text-embedding-3' in self.model else None,
        )
        return response.data[0].embedding


# ===================================================================
# Agent base class  (mirrors src.model.mula_tabpro.base.base.Agent)
# ===================================================================
class Agent:
    def __init__(
        self,
        llm_name=None,
        chains=None,
        PROMPT=None,
        agent_name='BaseAgent',
        logger_root='./',
        logger_file=None,
        self_correction=SELF_CORRECTION,
    ):
        self.gpt = GPTPOOL(model=llm_name)
        self.chains = chains
        self.PROMPT = PROMPT

        self.err_raise_cnt = 0
        self.MAX_ERR_RAISE_CNT = MAX_ERR_RAISE_CNT
        self.self_correction = self_correction

        self.name = agent_name
        self.logger = Logger(
            name=self.name.capitalize(), root=logger_root, log_file=logger_file
        )
        self.last_log = None
        self.cur_ins = None
        self.self_corr_inses = []
        self.icl_inses = []

    def process(self, data=None):
        pass

    def _record_error_raise(self, e):
        self.last_log = str(e)
        self.logger.log_message(
            level='error',
            msg=f'{self.name}: [ERROR_RECORD_FLAG] ' + str(e),
        )
        self.err_raise_cnt += 1
        if self.err_raise_cnt >= self.MAX_ERR_RAISE_CNT:
            self.logger.log_message(
                level='error',
                msg=f'{self.name}: [EXCEED_MAX_ERR_CNT_FLAG] ' + str(e),
            )
            self.err_raise_cnt = 0
            raise ValueError(
                f'E-19: Error raised more than {self.MAX_ERR_RAISE_CNT} times'
            )


# ===================================================================
# Lightweight utility functions (replacements for src.tools.utils)
# Used by the executor; avoids pulling in dataprep.
# ===================================================================

def cal_tokens(text: str) -> int:
    """Token count using tiktoken (matching AutoTQA's cal_tokens)."""
    if not text:
        return 0
    import tiktoken
    encoding = tiktoken.encoding_for_model("gpt-3.5-turbo")
    codelist = encoding.encode(text)
    return len(codelist)


def df_to_cotable_old(df, cut_line=22, row_flag='row'):
    """
    Convert a DataFrame to cotable-style string (matching AutoTQA format).
    Format:
        col : col1 | col2 | ...
        row1 : val1 | val2 | ...
        row2 : val1 | val2 | ...
        ......
    """
    if df is None or len(df) == 0:
        return 'col : (empty table)'
    from ..global_values import DEFAULT_ROW_CUT
    if cut_line is None:
        cut_line = DEFAULT_ROW_CUT
    ret = ""
    col_str = 'col : ' + ' | '.join(str(c) for c in df.columns) + '\n'
    ret += col_str
    for i in range(len(df)):
        if cut_line != -1 and i > cut_line - 1:
            ret += '......\n'
            break
        row_str = row_flag + str(i + 1) + ' : ' + ' | '.join([str(x) for x in df.iloc[i].values]) + '\n'
        ret += row_str
    return ret.strip()


def parse_any_string(text, code_type=None, hard_replace=None):
    """
    Extract code/plan text from LLM output (matching AutoTQA's parse_any_string).
    - If hard_replace is given, take everything after that marker.
    - If code_type is given, try to extract fenced code block of that type.
    - Otherwise strip triple-backtick fences.
    """
    if not isinstance(text, str):
        return ''
    raw = text.strip()

    # hard_replace: take content after the marker
    if hard_replace and hard_replace in raw:
        raw = raw.split(hard_replace, 1)[1].strip()

    # code_type extraction: try ```<code_type> ... ```
    if code_type:
        pattern = rf'```{re.escape(code_type.lower())}\s*\n?(.*?)```'
        m = re.search(pattern, raw, re.DOTALL | re.IGNORECASE)
        if m:
            return m.group(1).strip()
        # Also try without language tag
        pattern_plain = r'```\s*\n?(.*?)```'
        m = re.search(pattern_plain, raw, re.DOTALL)
        if m:
            return m.group(1).strip()

    # Generic backtick extraction
    if '```' in raw:
        parts = raw.split('```')
        if len(parts) >= 3:
            # Take the first fenced block
            block = parts[1]
            # Remove optional language tag on first line
            lines = block.split('\n', 1)
            if len(lines) > 1 and len(lines[0].strip()) < 20:
                return lines[1].strip()
            return block.strip()
        elif len(parts) == 2:
            return parts[1].strip()

    return raw


def parse_between_flag(text, flag_begin, flag_end):
    """
    Extract text between two flag markers (matching AutoTQA's parse_between_flag).
    E.g., parse_between_flag(text, '<plan>', '</plan>') extracts plan content.
    """
    if not isinstance(text, str):
        return ''
    begin_idx = text.find(flag_begin)
    end_idx = text.find(flag_end)
    if begin_idx == -1 or end_idx == -1 or begin_idx >= end_idx:
        return ''
    return text[begin_idx + len(flag_begin):end_idx].strip()
