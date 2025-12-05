"""
Example ARC-AGI-2 solver using vLLM + simple rule-based heuristics

THIS FILE IS JUST AN EXAMPLE SOLVER:

- You can:
    * Replace this with your own solver (GNN, HRM, custom C++ binary, etc.)
    * Remove vLLM usage if you don't want LLMs
    * Add more heuristics / algorithms / model calls

- You MUST preserve:
    * The class name `ARCSolver` (or at least the public interface used by
      the inference script).
    * The method signature:
          solve(train_examples: List[Dict], test_input: List[List[int]]) -> List[List[int]]
    * The output format: a rectangular 2D grid of integers 0-9

- You MUST NOT:
    * Perform any network calls in `solve()` (no internet during inference)
    * Read or depend on ground-truth `test_output` (it will fail)
"""

import json
import os
from typing import List, Dict, Optional


# This is the model *downloaded in prep phase* by default
# The prep-phase script imports this name
model_name = "unsloth/Meta-Llama-3.1-8B-Instruct"


class ARCSolver:
    """
    ARC solver with optional vLLM backend and rule-based fallback strategies

    You can completely replace the internals of this class as long as:

    - The constructor still exists (signature can be extended)
    - `solve(train_examples, test_input)` still returns a 2D int grid
    """

    def __init__(self, use_vllm: bool = True):
        self.use_vllm = use_vllm
        self.vllm_available = False
        self.vllm_client = None
        self.vllm_model_name: Optional[str] = None

        print("🔧 ARCSolver initialized (use_vllm=%s)" % self.use_vllm)

        if use_vllm:
            self._init_vllm_client()

        # rule-based strategies (fallback)
        self.strategies = [
            self._identity_transform,
            self._analyze_color_mapping,
            self._analyze_size_transform,
            self._analyze_pattern_transform,
            self._analyze_symmetry,
        ]

    # ------------------------------------------------------------------
    # vLLM-related helpers
    # ------------------------------------------------------------------

    def _init_vllm_client(self) -> None:
        """
        Initialize vLLM client and discover actual model name.

        This assumes that a vLLM-compatible server is reachable at
        VLLM_API_BASE (e.g. http://vllm-container:8000).
        """
        try:
            from openai import OpenAI

            vllm_api_base = os.environ.get("VLLM_API_BASE", "http://vllm-container:8000")
            print(f"🌐 Attempting to connect to vLLM at: {vllm_api_base}")

            self.vllm_client = OpenAI(
                base_url=f"{vllm_api_base}/v1",
                api_key="dummy",  # vLLM does not require a real API key
            )

            try:
                models = self.vllm_client.models.list()
                self.vllm_available = True
                model_ids = [m.id for m in models.data]
                print(f"✓ vLLM connection successful! Available models: {model_ids}")

                if model_ids:
                    self.vllm_model_name = model_ids[0]
                    print(f"✓ Using vLLM model name: {self.vllm_model_name}")
                else:
                    print("⚠ No models reported by vLLM server")
                    self.vllm_available = False
                    self.vllm_model_name = None
            except Exception as e:
                print(f"⚠ vLLM connection test failed: {e}")
                print("  Falling back to rule-based methods")
                self.vllm_available = False
                self.vllm_model_name = None

        except ImportError:
            print("⚠ OpenAI client not installed, using rule-based methods only")
            self.vllm_available = False
            self.vllm_model_name = None
        except Exception as e:
            print(f"⚠ Failed to initialize vLLM client: {e}")
            self.vllm_available = False
            self.vllm_model_name = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def solve(
        self,
        train_examples: List[Dict],
        test_input: List[List[int]],
    ) -> List[List[int]]:
        """
        Learn from training examples and apply to test input
        Uses ensemble of methods: LLM, transformation chain detection, and heuristics

        Args:
            train_examples: List of dicts with 'input' and 'output' grids.
            test_input: The test input grid to solve.

        Returns:
            A 2D grid (list of lists) of ints in [0, 9].
        """
        predictions = []

        # Method 1: Enhanced vLLM with multiple attempts
        if self.vllm_available and self.vllm_client and self.vllm_model_name:
            try:
                result = self._solve_with_vllm_enhanced(train_examples, test_input)
                if result and self._is_valid_output(result):
                    predictions.append(('llm', result))
                    print("    ✓ LLM prediction generated")
            except Exception as e:
                print(f"    ⚠ vLLM solve failed: {e}")

        # Method 2: Transformation chain detection (critical for ARC-AGI-2)
        try:
            result = self._solve_with_chain_detection(train_examples, test_input)
            if result and self._is_valid_output(result):
                predictions.append(('chain', result))
                print("    ✓ Chain detection prediction generated")
        except Exception as e:
            print(f"    ⚠ Chain detection failed: {e}")

        # Method 3: Enhanced rule-based solver
        try:
            transformation = self._identify_transformation(train_examples)
            if transformation and transformation.get("type"):
                result = self._apply_learned_transformation(test_input, transformation)
                if result and self._is_valid_output(result):
                    predictions.append(('rules', result))
            else:
                result = self._apply_strategy(test_input, train_examples)
                if result and self._is_valid_output(result):
                    predictions.append(('heuristics', result))
        except Exception as e:
            print(f"    ⚠ Rule-based solver failed: {e}")

        # Ensemble voting: if multiple methods agree, use consensus
        if len(predictions) >= 2:
            for i, (method1, pred1) in enumerate(predictions):
                for method2, pred2 in predictions[i+1:]:
                    if pred1 == pred2:
                        print(f"    ✓ Consensus: {method1} + {method2}")
                        return pred1

        # If no consensus, prefer LLM result, then chain detection, then others
        for preferred_method in ['llm', 'chain', 'rules', 'heuristics']:
            for method, pred in predictions:
                if method == preferred_method:
                    print(f"    ✓ Using {method} (no consensus)")
                    return pred

        # Fallback: return first valid prediction or identity
        if predictions:
            method, pred = predictions[0]
            print(f"    ✓ Using {method} (fallback)")
            return pred

        # Last resort: identity transform
        print("    ⚠ All methods failed, using identity")
        return [row[:] for row in test_input]

    # ------------------------------------------------------------------
    # vLLM solving
    # ------------------------------------------------------------------

    def _solve_with_vllm_enhanced(
        self,
        train_examples: List[Dict],
        test_input: List[List[int]],
    ) -> Optional[List[List[int]]]:
        """Enhanced vLLM solving with multiple attempts and better prompting"""
        prompt = self._create_arc_prompt_enhanced(train_examples, test_input)

        # Try multiple times with different temperatures for better results
        attempts = [
            {"temperature": 0.0, "max_tokens": 2000},
            {"temperature": 0.1, "max_tokens": 2000},
        ]

        for attempt_config in attempts:
            try:
                response = self.vllm_client.chat.completions.create(
                    model=self.vllm_model_name,
                    messages=[
                        {
                            "role": "system",
                            "content": (
                                "You are an expert at solving ARC (Abstraction and Reasoning Corpus) "
                                "puzzles. ARC-AGI-2 problems use transformation chains. "
                                "Think step by step: (1) Identify the base transformation pattern "
                                "from input to output, (2) Identify any transformation chain applied "
                                "to outputs, (3) Apply both sequentially to the test input. "
                                "Return ONLY a valid JSON array representing the output grid."
                            ),
                        },
                        {"role": "user", "content": prompt},
                    ],
                    temperature=attempt_config["temperature"],
                    max_tokens=attempt_config["max_tokens"],
                )

                content = response.choices[0].message.content.strip()
                output_grid = self._parse_llm_response(content)

                if output_grid and self._is_valid_output(output_grid):
                    return output_grid

            except json.JSONDecodeError:
                continue
            except Exception as e:
                print(f"    ⚠ LLM attempt failed: {e}")
                continue

        return None

    def _solve_with_vllm(
        self,
        train_examples: List[Dict],
        test_input: List[List[int]],
    ) -> Optional[List[List[int]]]:
        """Legacy method - redirects to enhanced version"""
        return self._solve_with_vllm_enhanced(train_examples, test_input)

    def _parse_llm_response(self, content: str) -> Optional[List[List[int]]]:
        """Parse LLM response to extract grid"""
        # Extract JSON from markdown code blocks if present
        if "```json" in content:
            content = content.split("```json")[1].split("```")[0].strip()
        elif "```" in content:
            content = content.split("```")[1].split("```")[0].strip()

        try:
            output_grid = json.loads(content)
            if isinstance(output_grid, list) and all(isinstance(row, list) for row in output_grid):
                return output_grid
        except:
            pass

        return None

    def _create_arc_prompt_enhanced(
        self,
        train_examples: List[Dict],
        test_input: List[List[int]],
    ) -> str:
        """Create enhanced prompt with chain-of-thought reasoning for ARC-AGI-2"""
        prompt = """Solve this ARC-AGI-2 puzzle. These problems use transformation chains.

STEP 1: Analyze Base Transformation
Look at each training example's input → output transformation.
Identify the core pattern/rule that transforms input to output.

STEP 2: Identify Transformation Chain
Compare the training outputs - do they share a common transformation?
Common chains include: rotations (180°, 270°), flips (horizontal, vertical, diagonal),
color swaps, gravity effects (down, up, left, right), scaling (zoom 2x, downsample 2x).

STEP 3: Apply to Test Input
First apply the base transformation from Step 1, then apply the transformation chain from Step 2.

Training Examples:
"""
        for i, example in enumerate(train_examples, 1):
            prompt += f"\nExample {i}:\n"
            prompt += f"Input:\n{self._grid_to_string(example['input'])}\n"
            prompt += f"Output:\n{self._grid_to_string(example['output'])}\n"

        prompt += f"\nTest Input:\n{self._grid_to_string(test_input)}\n"
        prompt += "\nReturn ONLY the final output grid as a JSON array. No explanation."

        return prompt

    def _create_arc_prompt(
        self,
        train_examples: List[Dict],
        test_input: List[List[int]],
    ) -> str:
        """Legacy method - redirects to enhanced version"""
        return self._create_arc_prompt_enhanced(train_examples, test_input)

    def _grid_to_string(self, grid: List[List[int]]) -> str:
        """Convert grid to visual string representation"""
        return "\n".join(" ".join(str(v) for v in row) for row in grid)

    # ------------------------------------------------------------------
    # Heuristic / rule-based methods
    # ------------------------------------------------------------------

    def _identify_transformation(self, examples: List[Dict]) -> Dict:
        """Analyze training examples to identify a simple transformation rule"""
        if not examples:
            return {}

        output_sizes = [(len(ex["output"]), len(ex["output"][0])) for ex in examples]
        same_output_size = len(set(output_sizes)) == 1

        size_preserved = all(
            len(ex["input"]) == len(ex["output"])
            and len(ex["input"][0]) == len(ex["output"][0])
            for ex in examples
        )

        color_mappings = []
        for ex in examples:
            in_colors = self._get_colors(ex["input"])
            out_colors = self._get_colors(ex["output"])
            color_mappings.append((in_colors, out_colors))

        transformation: Dict = {
            "same_output_size": same_output_size,
            "size_preserved": size_preserved,
            "color_mappings": color_mappings,
            "num_examples": len(examples),
        }

        if size_preserved and len(examples) > 0:
            rotation_count = sum(
                1 for ex in examples if self._is_rotated(ex["input"], ex["output"])
            )
            flip_count = sum(
                1 for ex in examples if self._is_flipped(ex["input"], ex["output"])
            )

            if rotation_count == len(examples):
                transformation["type"] = "rotation"
            elif flip_count == len(examples):
                transformation["type"] = "flip"

        return transformation

    def _apply_learned_transformation(
        self,
        grid: List[List[int]],
        transformation: Dict,
    ) -> List[List[int]]:
        """Apply a learned global transformation (rotation / flip)"""
        if transformation.get("type") == "rotation":
            return self._rotate_90(grid)
        elif transformation.get("type") == "flip":
            return self._flip_horizontal(grid)
        return [row[:] for row in grid]

    def _apply_strategy(
        self,
        grid: List[List[int]],
        examples: List[Dict],
    ) -> List[List[int]]:
        """Try different strategies based on examples"""
        if not examples:
            return [row[:] for row in grid]

        target_size = (len(examples[0]["output"]), len(examples[0]["output"][0]))
        if all(
            len(ex["output"]) == target_size[0]
            and len(ex["output"][0]) == target_size[1]
            for ex in examples
        ):
            if target_size[0] < len(grid) or target_size[1] < len(grid[0]):
                return self._crop_to_size(grid, target_size)
            elif target_size[0] > len(grid) or target_size[1] > len(grid[0]):
                return self._expand_to_size(grid, target_size)

        for strategy in self.strategies:
            try:
                result = strategy(grid, examples)
                if self._is_valid_output(result):
                    return result
            except Exception:
                continue

        return [row[:] for row in grid]

    # ------------------------------------------------------------------
    # Small helpers
    # ------------------------------------------------------------------

    def _is_valid_output(self, grid: List[List[int]]) -> bool:
        """Check if output grid is rectangular and within allowed size / values"""
        if not grid or not grid[0]:
            return False

        if len(grid) > 30 or len(grid[0]) > 30:
            return False

        width = len(grid[0])
        for row in grid:
            if len(row) != width:
                return False
            for val in row:
                if not isinstance(val, int) or not (0 <= val <= 9):
                    return False

        return True

    def _get_colors(self, grid: List[List[int]]) -> set:
        """Get set of colors used in a grid"""
        colors = set()
        for row in grid:
            colors.update(row)
        return colors

    def _is_rotated(self, grid1: List[List[int]], grid2: List[List[int]]) -> bool:
        """Check if grid2 is a 90° rotation of grid1"""
        if len(grid1) == len(grid2[0]) and len(grid1[0]) == len(grid2):
            rotated = self._rotate_90(grid1)
            return rotated == grid2
        return False

    def _is_flipped(self, grid1: List[List[int]], grid2: List[List[int]]) -> bool:
        """Check if grid2 is a horizontal flip of grid1"""
        if len(grid1) == len(grid2) and len(grid1[0]) == len(grid2[0]):
            flipped = self._flip_horizontal(grid1)
            return flipped == grid2
        return False

    def _rotate_90(self, grid: List[List[int]]) -> List[List[int]]:
        """Rotate grid 90 degrees clockwise"""
        h, w = len(grid), len(grid[0])
        rotated = [[0] * h for _ in range(w)]
        for i in range(h):
            for j in range(w):
                rotated[j][h - 1 - i] = grid[i][j]
        return rotated

    def _flip_horizontal(self, grid: List[List[int]]) -> List[List[int]]:
        """Flip grid horizontally"""
        return [row[::-1] for row in grid]

    def _crop_to_size(self, grid: List[List[int]], target_size: tuple[int, int]) -> List[List[int]]:
        """Crop grid to target size"""
        h, w = target_size
        return [row[:w] for row in grid[:h]]

    def _expand_to_size(self, grid: List[List[int]], target_size: tuple[int, int]) -> List[List[int]]:
        """Expand grid to target size by padding with zeros"""
        h, w = target_size
        result = [[0] * w for _ in range(h)]
        for i in range(min(len(grid), h)):
            for j in range(min(len(grid[0]), w)):
                result[i][j] = grid[i][j]
        return result

    def _identity_transform(
        self,
        grid: List[List[int]],
        examples: Optional[List[Dict]] = None,
    ) -> List[List[int]]:
        """Return the grid as-is"""
        return [row[:] for row in grid]

    def _analyze_color_mapping(
        self,
        grid: List[List[int]],
        examples: Optional[List[Dict]] = None,
    ) -> List[List[int]]:
        """Analyze global color remapping across examples and apply"""
        if not examples:
            return grid

        color_map: Dict[int, int] = {}
        for ex in examples:
            in_flat = [val for row in ex["input"] for val in row]
            out_flat = [val for row in ex["output"] for val in row]

            if len(in_flat) == len(out_flat):
                for i, o in zip(in_flat, out_flat):
                    if i != o:
                        if i in color_map and color_map[i] != o:
                            color_map = {}
                            break
                        color_map[i] = o

        if color_map:
            result = []
            for row in grid:
                result.append([color_map.get(val, val) for val in row])
            return result

        return grid

    def _analyze_size_transform(
        self,
        grid: List[List[int]],
        examples: Optional[List[Dict]] = None,
    ) -> List[List[int]]:
        """Analyze coarse downscaling patterns across examples"""
        if not examples:
            return grid

        all_smaller = all(
            len(ex["output"]) <= len(ex["input"])
            and len(ex["output"][0]) <= len(ex["input"][0])
            for ex in examples
        )

        if all_smaller and len(grid) > 2:
            result: List[List[int]] = []
            for i in range(0, len(grid), 2):
                row: List[int] = []
                for j in range(0, len(grid[0]), 2):
                    row.append(grid[i][j])
                if row:
                    result.append(row)
            if result and result[0]:
                return result

        return grid

    def _analyze_pattern_transform(
        self,
        grid: List[List[int]],
        examples: Optional[List[Dict]] = None,
    ) -> List[List[int]]:
        """Example pattern-completion heuristic"""
        return self._pattern_complete(grid)

    def _analyze_symmetry(
        self,
        grid: List[List[int]],
        examples: Optional[List[Dict]] = None,
    ) -> List[List[int]]:
        """Check for full horizontal symmetry across examples"""
        if examples:
            flip_count = sum(
                1 for ex in examples if self._is_flipped(ex["input"], ex["output"])
            )
            if flip_count == len(examples):
                return self._flip_horizontal(grid)
        return grid

    def _pattern_complete(self, grid: List[List[int]]) -> List[List[int]]:
        """Toy pattern completion example"""
        h = len(grid)
        w = len(grid[0]) if grid else 0

        if h < 3 or w < 3:
            return grid

        result = [row[:] for row in grid]
        for i in range(h):
            if result[i][0] == result[i][-1] and result[i][0] != 0:
                for j in range(1, w // 2):
                    if result[i][j] == 0:
                        result[i][j] = result[i][w - 1 - j]
                    elif result[i][w - 1 - j] == 0:
                        result[i][w - 1 - j] = result[i][j]

        return result

    # ------------------------------------------------------------------
    # Transformation Chain Detection (Critical for ARC-AGI-2)
    # ------------------------------------------------------------------

    def _solve_with_chain_detection(
        self,
        train_examples: List[Dict],
        test_input: List[List[int]],
    ) -> Optional[List[List[int]]]:
        """Solve by detecting and applying transformation chain"""
        if len(train_examples) < 1:
            return None

        # Detect transformation chain applied to outputs
        chain = self._detect_transformation_chain(train_examples)
        if not chain:
            return None

        # Solve base transformation (input → output before chain)
        base_output = self._solve_base_transformation(train_examples, test_input)
        if not base_output:
            return None

        # Apply transformation chain
        result = self._apply_transformation_chain(base_output, chain)
        return result if self._is_valid_output(result) else None

    def _detect_transformation_chain(
        self,
        train_examples: List[Dict]
    ) -> List[Dict]:
        """Detect transformation chain applied to outputs"""
        if len(train_examples) < 2:
            return []

        chain = []

        # Check for rotations on outputs
        if self._all_rotated_180_outputs(train_examples):
            chain.append({'name': 'rotate_180', 'params': None})
        elif self._all_rotated_270_outputs(train_examples):
            chain.append({'name': 'rotate_270', 'params': None})

        # Check for transpose
        if self._all_transposed_outputs(train_examples):
            chain.append({'name': 'transpose', 'params': None})

        # Check for flips
        if self._all_flipped_horizontal_outputs(train_examples):
            chain.append({'name': 'flip_horizontal', 'params': None})
        elif self._all_flipped_vertical_outputs(train_examples):
            chain.append({'name': 'flip_vertical', 'params': None})

        # Check for color swaps
        color_map = self._detect_output_color_mapping(train_examples)
        if color_map:
            chain.append({'name': 'swap_colors', 'params': color_map})

        return chain

    def _solve_base_transformation(
        self,
        train_examples: List[Dict],
        test_input: List[List[int]],
    ) -> Optional[List[List[int]]]:
        """Solve the base transformation (before chain)"""
        # Try to reverse-engineer: if we know the chain, try to reverse it
        # For now, use simple pattern matching
        if len(train_examples) == 1:
            ex = train_examples[0]
            # Try simple transformations
            if ex['input'] == ex['output']:
                return test_input
            # Try to find mapping
            return self._apply_simple_mapping(ex, test_input)

        # Multiple examples: find common pattern
        return self._find_common_pattern(train_examples, test_input)

    def _apply_transformation_chain(
        self,
        grid: List[List[int]],
        chain: List[Dict]
    ) -> List[List[int]]:
        """Apply transformation chain to grid"""
        result = grid
        for transform in chain:
            result = self._apply_single_transform(
                result,
                transform['name'],
                transform.get('params')
            )
        return result

    def _apply_single_transform(
        self,
        grid: List[List[int]],
        name: str,
        params: Optional[Dict]
    ) -> List[List[int]]:
        """Apply a single transformation"""
        if name == 'rotate_180':
            return self._rotate_180(grid)
        elif name == 'rotate_270':
            return self._rotate_270(grid)
        elif name == 'transpose':
            return self._transpose(grid)
        elif name == 'flip_horizontal':
            return self._flip_horizontal(grid)
        elif name == 'flip_vertical':
            return self._flip_vertical(grid)
        elif name == 'swap_colors' and params:
            return self._swap_colors(grid, params)
        else:
            return grid

    def _rotate_180(self, grid: List[List[int]]) -> List[List[int]]:
        """Rotate 180 degrees"""
        return [row[::-1] for row in grid[::-1]]

    def _rotate_270(self, grid: List[List[int]]) -> List[List[int]]:
        """Rotate 270 degrees clockwise"""
        h, w = len(grid), len(grid[0])
        rotated = [[0] * h for _ in range(w)]
        for i in range(h):
            for j in range(w):
                rotated[w - 1 - j][i] = grid[i][j]
        return rotated

    def _transpose(self, grid: List[List[int]]) -> List[List[int]]:
        """Transpose grid"""
        return [list(row) for row in zip(*grid)]

    def _flip_vertical(self, grid: List[List[int]]) -> List[List[int]]:
        """Flip vertically"""
        return grid[::-1]

    def _swap_colors(self, grid: List[List[int]], color_map: Dict[int, int]) -> List[List[int]]:
        """Swap colors according to mapping"""
        return [[color_map.get(v, v) for v in row] for row in grid]

    def _all_rotated_180_outputs(self, examples: List[Dict]) -> bool:
        """Check if all outputs are 180° rotated relative to a common base"""
        if len(examples) < 2:
            return False
        # Simplified check - compare output patterns
        first_output = examples[0]['output']
        rotated = self._rotate_180(first_output)
        return all(ex['output'] == rotated for ex in examples[1:])

    def _all_rotated_270_outputs(self, examples: List[Dict]) -> bool:
        """Check if all outputs are 270° rotated"""
        if len(examples) < 2:
            return False
        first_output = examples[0]['output']
        rotated = self._rotate_270(first_output)
        return all(ex['output'] == rotated for ex in examples[1:])

    def _all_transposed_outputs(self, examples: List[Dict]) -> bool:
        """Check if all outputs are transposed"""
        if len(examples) < 2:
            return False
        first_output = examples[0]['output']
        transposed = self._transpose(first_output)
        return all(ex['output'] == transposed for ex in examples[1:])

    def _all_flipped_horizontal_outputs(self, examples: List[Dict]) -> bool:
        """Check if all outputs are horizontally flipped"""
        if len(examples) < 2:
            return False
        first_output = examples[0]['output']
        flipped = self._flip_horizontal(first_output)
        return all(ex['output'] == flipped for ex in examples[1:])

    def _all_flipped_vertical_outputs(self, examples: List[Dict]) -> bool:
        """Check if all outputs are vertically flipped"""
        if len(examples) < 2:
            return False
        first_output = examples[0]['output']
        flipped = self._flip_vertical(first_output)
        return all(ex['output'] == flipped for ex in examples[1:])

    def _detect_output_color_mapping(self, examples: List[Dict]) -> Optional[Dict[int, int]]:
        """Detect color mapping from outputs"""
        if len(examples) < 2:
            return None
        # Compare outputs to find consistent color swaps
        color_map = {}
        for i in range(len(examples) - 1):
            out1 = [v for row in examples[i]['output'] for v in row]
            out2 = [v for row in examples[i+1]['output'] for v in row]
            if len(out1) == len(out2):
                for v1, v2 in zip(out1, out2):
                    if v1 != v2:
                        if v1 in color_map and color_map[v1] != v2:
                            return None  # Inconsistent
                        color_map[v1] = v2
        return color_map if color_map else None

    def _apply_simple_mapping(self, example: Dict, test_input: List[List[int]]) -> Optional[List[List[int]]]:
        """Apply simple mapping from example"""
        # Try identity first
        if example['input'] == example['output']:
            return test_input
        # Try rotation
        if self._is_rotated(example['input'], example['output']):
            return self._rotate_90(test_input)
        # Try flip
        if self._is_flipped(example['input'], example['output']):
            return self._flip_horizontal(test_input)
        return None

    def _find_common_pattern(self, examples: List[Dict], test_input: List[List[int]]) -> Optional[List[List[int]]]:
        """Find common pattern across examples"""
        # Simplified: try to find if all examples share a transformation
        if len(examples) < 2:
            return None

        # Check if all have same transformation type
        transformations = []
        for ex in examples:
            if ex['input'] == ex['output']:
                transformations.append('identity')
            elif self._is_rotated(ex['input'], ex['output']):
                transformations.append('rotate')
            elif self._is_flipped(ex['input'], ex['output']):
                transformations.append('flip')

        if len(set(transformations)) == 1:
            transform_type = transformations[0]
            if transform_type == 'identity':
                return test_input
            elif transform_type == 'rotate':
                return self._rotate_90(test_input)
            elif transform_type == 'flip':
                return self._flip_horizontal(test_input)

        return None
