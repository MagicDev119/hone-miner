"""
Enhanced ARC-AGI-2 Solver with Chain-of-Thought, Transformation Detection, and Ensemble Methods

This is an improved version of arc_solver_llm.py with:
1. Enhanced LLM prompting with chain-of-thought
2. Transformation chain detection
3. Ensemble methods
4. Better pattern recognition
5. Output validation
"""

import json
import os
from typing import List, Dict, Optional, Tuple
from collections import Counter


# Model configuration - use larger model if GPU allows
model_name = os.getenv("VLLM_MODEL", "unsloth/Meta-Llama-3.1-8B-Instruct")


class ARCSolverEnhanced:
    """
    Enhanced ARC solver with multiple strategies and ensemble voting
    """

    def __init__(self, use_vllm: bool = True):
        self.use_vllm = use_vllm
        self.vllm_available = False
        self.vllm_client = None
        self.vllm_model_name: Optional[str] = None
        
        # Track method success for debugging
        self.method_stats = {
            'llm_cot': 0,
            'chain_detection': 0,
            'heuristics': 0,
            'pattern_match': 0
        }

        print("🔧 ARCSolverEnhanced initialized (use_vllm=%s)" % self.use_vllm)

        if use_vllm:
            self._init_vllm_client()

    # ------------------------------------------------------------------
    # vLLM Initialization
    # ------------------------------------------------------------------

    def _init_vllm_client(self) -> None:
        """Initialize vLLM client"""
        try:
            from openai import OpenAI

            vllm_api_base = os.environ.get("VLLM_API_BASE", "http://vllm-container:8000")
            print(f"🌐 Connecting to vLLM at: {vllm_api_base}")

            self.vllm_client = OpenAI(
                base_url=f"{vllm_api_base}/v1",
                api_key="dummy",
            )

            try:
                models = self.vllm_client.models.list()
                self.vllm_available = True
                model_ids = [m.id for m in models.data]
                print(f"✓ vLLM connected! Models: {model_ids}")

                if model_ids:
                    self.vllm_model_name = model_ids[0]
                    print(f"✓ Using model: {self.vllm_model_name}")
                else:
                    self.vllm_available = False
            except Exception as e:
                print(f"⚠ vLLM connection failed: {e}")
                self.vllm_available = False

        except ImportError:
            print("⚠ OpenAI client not installed")
            self.vllm_available = False
        except Exception as e:
            print(f"⚠ Failed to initialize vLLM: {e}")
            self.vllm_available = False

    # ------------------------------------------------------------------
    # Main Solve Method with Ensemble
    # ------------------------------------------------------------------

    def solve(
        self,
        train_examples: List[Dict],
        test_input: List[List[int]],
    ) -> List[List[int]]:
        """
        Solve using ensemble of methods
        """
        predictions = []

        # Method 1: Enhanced LLM with Chain-of-Thought
        if self.vllm_available:
            try:
                pred = self._solve_with_vllm_enhanced(train_examples, test_input)
                if pred and self._is_valid_output(pred):
                    predictions.append(('llm_cot', pred))
            except Exception as e:
                print(f"    ⚠ LLM method failed: {e}")

        # Method 2: Transformation Chain Detection
        try:
            pred = self._solve_with_chain_detection(train_examples, test_input)
            if pred and self._is_valid_output(pred):
                predictions.append(('chain_detection', pred))
        except Exception as e:
            print(f"    ⚠ Chain detection failed: {e}")

        # Method 3: Advanced Heuristics
        try:
            pred = self._solve_with_advanced_heuristics(train_examples, test_input)
            if pred and self._is_valid_output(pred):
                predictions.append(('heuristics', pred))
        except Exception as e:
            print(f"    ⚠ Heuristics failed: {e}")

        # Method 4: Pattern Matching
        try:
            pred = self._solve_with_pattern_matching(train_examples, test_input)
            if pred and self._is_valid_output(pred):
                predictions.append(('pattern_match', pred))
        except Exception as e:
            print(f"    ⚠ Pattern matching failed: {e}")

        # Ensemble voting
        if predictions:
            # Check for consensus (multiple methods agree)
            for i, (method1, pred1) in enumerate(predictions):
                for method2, pred2 in predictions[i+1:]:
                    if pred1 == pred2:
                        print(f"    ✓ Consensus: {method1} + {method2}")
                        return pred1

            # If no consensus, prefer LLM result
            for method, pred in predictions:
                if method.startswith('llm'):
                    print(f"    ✓ Using {method}")
                    return pred

            # Fallback to first valid prediction
            method, pred = predictions[0]
            print(f"    ✓ Using {method} (fallback)")
            return pred

        # Last resort: identity transform
        print("    ⚠ All methods failed, using identity")
        return [row[:] for row in test_input]

    # ------------------------------------------------------------------
    # Method 1: Enhanced LLM with Chain-of-Thought
    # ------------------------------------------------------------------

    def _solve_with_vllm_enhanced(
        self,
        train_examples: List[Dict],
        test_input: List[List[int]],
    ) -> Optional[List[List[int]]]:
        """Enhanced LLM solving with chain-of-thought prompting"""
        prompt = self._create_enhanced_prompt(train_examples, test_input)

        try:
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
                                    "Think step by step: (1) Identify base transformation, "
                                    "(2) Identify transformation chain, (3) Apply both to test input."
                                ),
                            },
                            {"role": "user", "content": prompt},
                        ],
                        temperature=attempt_config["temperature"],
                        max_tokens=attempt_config["max_tokens"],
                    )

                    content = response.choices[0].message.content.strip()
                    pred = self._parse_llm_response(content)
                    
                    if pred and self._is_valid_output(pred):
                        return pred
                except:
                    continue

            return None

        except Exception as e:
            print(f"    ⚠ LLM API error: {e}")
            return None

    def _create_enhanced_prompt(
        self,
        train_examples: List[Dict],
        test_input: List[List[int]],
    ) -> str:
        """Create enhanced prompt with chain-of-thought structure"""
        prompt = """Solve this ARC-AGI-2 puzzle. These problems use transformation chains.

STEP 1: Analyze Base Transformation
Look at each training example's input → output transformation.
Describe the core pattern/rule.

STEP 2: Identify Transformation Chain
Compare training outputs - do they share a common transformation?
Common chains: rotations, flips, color swaps, gravity, scaling.

STEP 3: Apply to Test Input
First apply base transformation, then apply chain.

Training Examples:
"""
        for i, ex in enumerate(train_examples, 1):
            prompt += f"\nExample {i}:\n"
            prompt += f"Input:\n{self._grid_to_string(ex['input'])}\n"
            prompt += f"Output:\n{self._grid_to_string(ex['output'])}\n"

        prompt += f"\nTest Input:\n{self._grid_to_string(test_input)}\n"
        prompt += "\nReturn ONLY the output grid as JSON array. No explanation."

        return prompt

    def _grid_to_string(self, grid: List[List[int]]) -> str:
        """Convert grid to visual string"""
        return "\n".join(" ".join(str(v) for v in row) for row in grid)

    def _parse_llm_response(self, content: str) -> Optional[List[List[int]]]:
        """Parse LLM response to extract grid"""
        # Remove markdown code blocks
        if "```json" in content:
            content = content.split("```json")[1].split("```")[0].strip()
        elif "```" in content:
            content = content.split("```")[1].split("```")[0].strip()

        try:
            output = json.loads(content)
            if isinstance(output, list) and all(isinstance(row, list) for row in output):
                return output
        except:
            pass

        return None

    # ------------------------------------------------------------------
    # Method 2: Transformation Chain Detection
    # ------------------------------------------------------------------

    def _solve_with_chain_detection(
        self,
        train_examples: List[Dict],
        test_input: List[List[int]],
    ) -> Optional[List[List[int]]]:
        """Solve by detecting and applying transformation chain"""
        if len(train_examples) < 1:
            return None

        # Detect transformation chain
        chain = self._detect_transformation_chain(train_examples)
        if not chain:
            return None

        # Solve base transformation (input → output before chain)
        base_output = self._solve_base_transformation(train_examples, test_input)
        if not base_output:
            return None

        # Apply transformation chain
        result = self._apply_transformation_chain(base_output, chain)
        return result

    def _detect_transformation_chain(
        self,
        train_examples: List[Dict]
    ) -> List[Dict]:
        """Detect transformation chain applied to outputs"""
        if len(train_examples) < 2:
            return []

        chain = []

        # Check for rotations
        if self._all_rotated_180(train_examples):
            chain.append({'name': 'rotate_180', 'params': None})
        elif self._all_rotated_270(train_examples):
            chain.append({'name': 'rotate_270', 'params': None})

        # Check for transpose
        if self._all_transposed(train_examples):
            chain.append({'name': 'transpose', 'params': None})

        # Check for flips
        if self._all_flipped_horizontal(train_examples):
            chain.append({'name': 'flip_horizontal', 'params': None})
        elif self._all_flipped_vertical(train_examples):
            chain.append({'name': 'flip_vertical', 'params': None})

        # Check for color swaps
        color_map = self._detect_color_mapping(train_examples)
        if color_map:
            chain.append({'name': 'swap_colors', 'params': color_map})

        # Check for gravity
        gravity_dir = self._detect_gravity(train_examples)
        if gravity_dir:
            chain.append({'name': f'gravity_{gravity_dir}', 'params': None})

        # Check for scaling
        scale = self._detect_scaling(train_examples)
        if scale:
            chain.append({'name': scale, 'params': None})

        return chain

    def _solve_base_transformation(
        self,
        train_examples: List[Dict],
        test_input: List[List[int]],
    ) -> Optional[List[List[int]]]:
        """Solve the base transformation (before chain)"""
        # Simple approach: try to reverse the chain and apply base rule
        # This is a simplified version - can be enhanced
        
        # For now, try simple pattern matching
        if len(train_examples) == 1:
            ex = train_examples[0]
            # Try to find a simple mapping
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
        elif name.startswith('gravity_'):
            direction = name.split('_')[1]
            return self._apply_gravity(grid, direction)
        elif name == 'zoom_2x':
            return self._zoom_2x(grid)
        elif name == 'downsample_2x':
            return self._downsample_2x(grid)
        else:
            return grid

    # ------------------------------------------------------------------
    # Method 3: Advanced Heuristics
    # ------------------------------------------------------------------

    def _solve_with_advanced_heuristics(
        self,
        train_examples: List[Dict],
        test_input: List[List[int]],
    ) -> Optional[List[List[int]]]:
        """Advanced heuristic-based solving"""
        if not train_examples:
            return None

        # Try color mapping
        color_map = self._detect_color_mapping(train_examples)
        if color_map:
            result = self._swap_colors(test_input, color_map)
            if self._is_valid_output(result):
                return result

        # Try size-based transformations
        if self._all_same_output_size(train_examples):
            target_size = (len(train_examples[0]['output']), 
                          len(train_examples[0]['output'][0]))
            if target_size != (len(test_input), len(test_input[0])):
                result = self._resize_grid(test_input, target_size)
                if self._is_valid_output(result):
                    return result

        # Try rotation/flip patterns
        for ex in train_examples:
            if self._is_rotated(ex['input'], ex['output']):
                result = self._rotate_90(test_input)
                if self._is_valid_output(result):
                    return result
            elif self._is_flipped(ex['input'], ex['output']):
                result = self._flip_horizontal(test_input)
                if self._is_valid_output(result):
                    return result

        return None

    # ------------------------------------------------------------------
    # Method 4: Pattern Matching
    # ------------------------------------------------------------------

    def _solve_with_pattern_matching(
        self,
        train_examples: List[Dict],
        test_input: List[List[int]],
    ) -> Optional[List[List[int]]]:
        """Pattern matching approach"""
        # Find most similar training example
        best_match = None
        best_score = -1

        for ex in train_examples:
            score = self._similarity_score(test_input, ex['input'])
            if score > best_score:
                best_score = score
                best_match = ex

        if best_match:
            # Try to apply same transformation
            transformation = self._infer_transformation(
                best_match['input'],
                best_match['output']
            )
            if transformation:
                return self._apply_transformation(test_input, transformation)

        return None

    # ------------------------------------------------------------------
    # Helper Methods
    # ------------------------------------------------------------------

    def _is_valid_output(self, grid: List[List[int]]) -> bool:
        """Validate output grid"""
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

    # Transformation detection helpers
    def _all_rotated_180(self, examples: List[Dict]) -> bool:
        """Check if all outputs are 180° rotated inputs"""
        for ex in examples:
            rotated = self._rotate_180(ex['input'])
            if rotated != ex['output']:
                return False
        return True

    def _all_rotated_270(self, examples: List[Dict]) -> bool:
        """Check if all outputs are 270° rotated inputs"""
        for ex in examples:
            rotated = self._rotate_270(ex['input'])
            if rotated != ex['output']:
                return False
        return True

    def _all_transposed(self, examples: List[Dict]) -> bool:
        """Check if all outputs are transposed inputs"""
        for ex in examples:
            transposed = self._transpose(ex['input'])
            if transposed != ex['output']:
                return False
        return True

    def _all_flipped_horizontal(self, examples: List[Dict]) -> bool:
        """Check if all outputs are horizontally flipped inputs"""
        for ex in examples:
            flipped = self._flip_horizontal(ex['input'])
            if flipped != ex['output']:
                return False
        return True

    def _all_flipped_vertical(self, examples: List[Dict]) -> bool:
        """Check if all outputs are vertically flipped inputs"""
        for ex in examples:
            flipped = self._flip_vertical(ex['input'])
            if flipped != ex['output']:
                return False
        return True

    def _detect_color_mapping(self, examples: List[Dict]) -> Optional[Dict[int, int]]:
        """Detect color mapping from examples"""
        color_map = {}
        for ex in examples:
            in_flat = [v for row in ex['input'] for v in row]
            out_flat = [v for row in ex['output'] for v in row]
            if len(in_flat) == len(out_flat):
                for i, o in zip(in_flat, out_flat):
                    if i != o:
                        if i in color_map and color_map[i] != o:
                            return None  # Inconsistent mapping
                        color_map[i] = o
        return color_map if color_map else None

    def _detect_gravity(self, examples: List[Dict]) -> Optional[str]:
        """Detect gravity direction"""
        # Simplified - check if objects "fall" in a direction
        # This is a placeholder - implement full gravity detection
        return None

    def _detect_scaling(self, examples: List[Dict]) -> Optional[str]:
        """Detect scaling transformation"""
        if not examples:
            return None
        in_h, in_w = len(examples[0]['input']), len(examples[0]['input'][0])
        out_h, out_w = len(examples[0]['output']), len(examples[0]['output'][0])
        
        if out_h == in_h * 2 and out_w == in_w * 2:
            return 'zoom_2x'
        elif out_h == in_h // 2 and out_w == in_w // 2:
            return 'downsample_2x'
        return None

    def _all_same_output_size(self, examples: List[Dict]) -> bool:
        """Check if all outputs have same size"""
        if not examples:
            return False
        size = (len(examples[0]['output']), len(examples[0]['output'][0]))
        return all(
            len(ex['output']) == size[0] and len(ex['output'][0]) == size[1]
            for ex in examples
        )

    # Grid operations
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

    def _flip_horizontal(self, grid: List[List[int]]) -> List[List[int]]:
        """Flip horizontally"""
        return [row[::-1] for row in grid]

    def _flip_vertical(self, grid: List[List[int]]) -> List[List[int]]:
        """Flip vertically"""
        return grid[::-1]

    def _swap_colors(self, grid: List[List[int]], color_map: Dict[int, int]) -> List[List[int]]:
        """Swap colors according to mapping"""
        return [[color_map.get(v, v) for v in row] for row in grid]

    def _apply_gravity(self, grid: List[List[int]], direction: str) -> List[List[int]]:
        """Apply gravity effect (simplified)"""
        # This is a placeholder - implement full gravity logic
        return grid

    def _zoom_2x(self, grid: List[List[int]]) -> List[List[int]]:
        """Zoom 2x"""
        result = []
        for row in grid:
            new_row = []
            for val in row:
                new_row.extend([val, val])
            result.append(new_row)
            result.append(new_row[:])
        return result

    def _downsample_2x(self, grid: List[List[int]]) -> List[List[int]]:
        """Downsample 2x"""
        result = []
        for i in range(0, len(grid), 2):
            row = []
            for j in range(0, len(grid[0]), 2):
                row.append(grid[i][j])
            if row:
                result.append(row)
        return result

    def _resize_grid(self, grid: List[List[int]], target_size: Tuple[int, int]) -> List[List[int]]:
        """Resize grid to target size"""
        h, w = target_size
        if h < len(grid) or w < len(grid[0]):
            # Crop
            return [row[:w] for row in grid[:h]]
        else:
            # Pad with zeros
            result = [[0] * w for _ in range(h)]
            for i in range(min(len(grid), h)):
                for j in range(min(len(grid[0]), w)):
                    result[i][j] = grid[i][j]
            return result

    def _is_rotated(self, grid1: List[List[int]], grid2: List[List[int]]) -> bool:
        """Check if grid2 is rotated version of grid1"""
        rotated = self._rotate_90(grid1)
        return rotated == grid2

    def _rotate_90(self, grid: List[List[int]]) -> List[List[int]]:
        """Rotate 90 degrees clockwise"""
        h, w = len(grid), len(grid[0])
        rotated = [[0] * h for _ in range(w)]
        for i in range(h):
            for j in range(w):
                rotated[j][h - 1 - i] = grid[i][j]
        return rotated

    def _is_flipped(self, grid1: List[List[int]], grid2: List[List[int]]) -> bool:
        """Check if grid2 is flipped version of grid1"""
        return (self._flip_horizontal(grid1) == grid2 or
                self._flip_vertical(grid1) == grid2)

    def _similarity_score(self, grid1: List[List[int]], grid2: List[List[int]]) -> float:
        """Calculate similarity score between grids"""
        if len(grid1) != len(grid2) or len(grid1[0]) != len(grid2[0]):
            return 0.0
        matches = sum(
            1 for i in range(len(grid1))
            for j in range(len(grid1[0]))
            if grid1[i][j] == grid2[i][j]
        )
        total = len(grid1) * len(grid1[0])
        return matches / total if total > 0 else 0.0

    def _apply_simple_mapping(self, example: Dict, test_input: List[List[int]]) -> Optional[List[List[int]]]:
        """Apply simple mapping from example"""
        # Placeholder - implement pattern matching
        return None

    def _find_common_pattern(self, examples: List[Dict], test_input: List[List[int]]) -> Optional[List[List[int]]]:
        """Find common pattern across examples"""
        # Placeholder - implement pattern finding
        return None

    def _infer_transformation(self, input_grid: List[List[int]], output_grid: List[List[int]]) -> Optional[str]:
        """Infer transformation from input to output"""
        # Try different transformations
        if self._rotate_180(input_grid) == output_grid:
            return 'rotate_180'
        if self._flip_horizontal(input_grid) == output_grid:
            return 'flip_horizontal'
        # Add more checks
        return None

    def _apply_transformation(self, grid: List[List[int]], transform: str) -> Optional[List[List[int]]]:
        """Apply transformation by name"""
        if transform == 'rotate_180':
            return self._rotate_180(grid)
        elif transform == 'flip_horizontal':
            return self._flip_horizontal(grid)
        # Add more
        return None

