#!/bin/bash
echo "======================================"
echo "PROJECT REQUIREMENTS CHECK"
echo "======================================"
echo ""

# Function to check file exists
check_file() {
    if [ -f "$1" ]; then
        echo "✓ $1"
        return 0
    else
        echo "✗ $1 MISSING"
        return 1
    fi
}

# Function to check directory exists
check_dir() {
    if [ -d "$1" ]; then
        echo "✓ $1/"
        return 0
    else
        echo "✗ $1/ MISSING"
        return 1
    fi
}

passed=0
failed=0

echo "Required Scripts:"
for file in scripts/train.py scripts/evaluate.py scripts/predict.py; do
    if check_file "$file"; then
        ((passed++))
    else
        ((failed++))
    fi
done

echo ""
echo "Required Configs:"
for file in configs/default.yaml configs/ablation.yaml; do
    if check_file "$file"; then
        ((passed++))
    else
        ((failed++))
    fi
done

echo ""
echo "Required Documentation:"
for file in README.md LICENSE requirements.txt pyproject.toml; do
    if check_file "$file"; then
        ((passed++))
    else
        ((failed++))
    fi
done

echo ""
echo "Required Source Directories:"
for dir in src/iterative_refinement_text_to_image_with_preference_guided_diffusion/data \
           src/iterative_refinement_text_to_image_with_preference_guided_diffusion/models \
           src/iterative_refinement_text_to_image_with_preference_guided_diffusion/training \
           src/iterative_refinement_text_to_image_with_preference_guided_diffusion/evaluation \
           src/iterative_refinement_text_to_image_with_preference_guided_diffusion/utils; do
    if check_dir "$dir"; then
        ((passed++))
    else
        ((failed++))
    fi
done

echo ""
echo "Required Test Files:"
for file in tests/test_data.py tests/test_model.py tests/test_training.py tests/conftest.py; do
    if check_file "$file"; then
        ((passed++))
    else
        ((failed++))
    fi
done

echo ""
echo "Custom Components Check:"
if grep -q "class RewardWeightedDenoisingLoss" src/iterative_refinement_text_to_image_with_preference_guided_diffusion/models/components.py; then
    echo "✓ RewardWeightedDenoisingLoss found"
    ((passed++))
else
    echo "✗ RewardWeightedDenoisingLoss missing"
    ((failed++))
fi

if grep -q "class PreferenceRewardEstimator" src/iterative_refinement_text_to_image_with_preference_guided_diffusion/models/components.py; then
    echo "✓ PreferenceRewardEstimator found"
    ((passed++))
else
    echo "✗ PreferenceRewardEstimator missing"
    ((failed++))
fi

if grep -q "class AdaptiveTimestepSampler" src/iterative_refinement_text_to_image_with_preference_guided_diffusion/models/components.py; then
    echo "✓ AdaptiveTimestepSampler found"
    ((passed++))
else
    echo "✗ AdaptiveTimestepSampler missing"
    ((failed++))
fi

echo ""
echo "Config Validation:"
if grep -q "use_preference_guidance: true" configs/default.yaml; then
    echo "✓ default.yaml has preference_guidance enabled"
    ((passed++))
else
    echo "✗ default.yaml missing preference_guidance"
    ((failed++))
fi

if grep -q "use_preference_guidance: false" configs/ablation.yaml; then
    echo "✓ ablation.yaml has preference_guidance disabled"
    ((passed++))
else
    echo "✗ ablation.yaml missing baseline config"
    ((failed++))
fi

# Check for scientific notation (should not exist)
if grep -E "[0-9]e-[0-9]" configs/*.yaml; then
    echo "✗ Scientific notation found in YAML (not allowed)"
    ((failed++))
else
    echo "✓ No scientific notation in YAML files"
    ((passed++))
fi

echo ""
echo "README Validation:"
readme_lines=$(wc -l < README.md)
if [ "$readme_lines" -le 200 ]; then
    echo "✓ README.md is $readme_lines lines (under 200 limit)"
    ((passed++))
else
    echo "✗ README.md is $readme_lines lines (over 200 limit)"
    ((failed++))
fi

if grep -q "MIT License" README.md; then
    echo "✓ README contains license reference"
    ((passed++))
else
    echo "✗ README missing license reference"
    ((failed++))
fi

echo ""
echo "======================================"
echo "SUMMARY: $passed passed, $failed failed"
echo "======================================"

if [ $failed -eq 0 ]; then
    echo "✓ ALL REQUIREMENTS MET"
    exit 0
else
    echo "✗ SOME REQUIREMENTS NOT MET"
    exit 1
fi
