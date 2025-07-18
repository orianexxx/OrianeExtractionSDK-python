#!/usr/bin/env python3
"""
Test runner script for OrianeExtractionSDK

This script provides easy ways to run different test suites:
- Unit tests
- Integration tests  
- Production pipeline tests
- Performance tests
- All tests

Usage:
    python run_tests.py --help
    python run_tests.py --unit
    python run_tests.py --integration
    python run_tests.py --production
    python run_tests.py --performance
    python run_tests.py --all
"""

import sys
import argparse
from pathlib import Path
import subprocess
import os

# Add the parent directory to the Python path
sys.path.insert(0, str(Path(__file__).parent.parent))

def run_pytest(test_files, markers=None, extra_args=None):
    """Run pytest with specified files and markers."""
    cmd = ["python", "-m", "pytest"]
    
    # Add test files
    if test_files:
        cmd.extend(test_files)
    
    # Add markers
    if markers:
        for marker in markers:
            cmd.extend(["-m", marker])
    
    # Add extra arguments
    if extra_args:
        cmd.extend(extra_args)
    
    # Common pytest arguments
    cmd.extend([
        "-v",                    # Verbose output
        "--tb=short",           # Short traceback format
        "--strict-markers",     # Strict marker checking
        "--durations=10",       # Show 10 slowest tests
        "--color=yes",          # Colored output
        "-x",                   # Stop on first failure
    ])
    
    print(f"Running: {' '.join(cmd)}")
    print("=" * 60)
    
    # Run the command
    result = subprocess.run(cmd, cwd=Path(__file__).parent.parent)
    return result.returncode

def main():
    parser = argparse.ArgumentParser(
        description="Test runner for OrianeExtractionSDK",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    python run_tests.py --unit                    # Run unit tests only
    python run_tests.py --integration             # Run integration tests
    python run_tests.py --production              # Run production pipeline tests
    python run_tests.py --performance             # Run performance tests
    python run_tests.py --all                     # Run all tests
    python run_tests.py --fast                    # Run fast tests (unit + some integration)
    python run_tests.py --slow                    # Run slow tests only
    python run_tests.py --custom test_file.py     # Run specific test file
        """
    )
    
    # Test selection arguments
    parser.add_argument("--unit", action="store_true", 
                       help="Run unit tests only")
    parser.add_argument("--integration", action="store_true", 
                       help="Run integration tests")
    parser.add_argument("--production", action="store_true", 
                       help="Run production pipeline tests")
    parser.add_argument("--performance", action="store_true", 
                       help="Run performance tests")
    parser.add_argument("--all", action="store_true", 
                       help="Run all tests")
    parser.add_argument("--fast", action="store_true", 
                       help="Run fast tests (unit + quick integration)")
    parser.add_argument("--slow", action="store_true", 
                       help="Run slow tests only")
    parser.add_argument("--custom", nargs="+", 
                       help="Run specific test files")
    
    # Output options
    parser.add_argument("--quiet", "-q", action="store_true", 
                       help="Quiet output")
    parser.add_argument("--verbose", "-v", action="store_true", 
                       help="Verbose output")
    parser.add_argument("--debug", action="store_true", 
                       help="Debug output with full tracebacks")
    parser.add_argument("--no-capture", action="store_true", 
                       help="Don't capture output (useful for debugging)")
    
    # Test filtering
    parser.add_argument("--keyword", "-k", 
                       help="Run tests matching keyword expression")
    parser.add_argument("--marker", "-m", 
                       help="Run tests with specific marker")
    
    # Coverage options
    parser.add_argument("--coverage", action="store_true", 
                       help="Generate coverage report")
    parser.add_argument("--html-coverage", action="store_true", 
                       help="Generate HTML coverage report")
    
    args = parser.parse_args()
    
    # Determine test files and markers
    test_files = []
    markers = []
    extra_args = []
    
    if args.unit:
        test_files.extend(["tests/test_unit_config.py", "tests/test_unit_processors.py"])
        markers.append("unit")
    
    if args.integration:
        test_files.extend(["tests/test_integration_full_pipeline.py"])
        markers.append("integration")
    
    if args.production:
        test_files.extend(["tests/test_production_pipeline.py"])
        markers.append("integration")
    
    if args.performance:
        markers.append("slow")
    
    if args.fast:
        markers.append("not slow")
    
    if args.slow:
        markers.append("slow")
    
    if args.all:
        test_files = ["tests/"]
    
    if args.custom:
        test_files.extend(args.custom)
    
    # Handle output options
    if args.quiet:
        extra_args.extend(["-q", "--tb=line"])
    elif args.verbose:
        extra_args.extend(["-v", "-s"])
    elif args.debug:
        extra_args.extend(["-vv", "-s", "--tb=long"])
    
    if args.no_capture:
        extra_args.append("-s")
    
    # Handle filtering
    if args.keyword:
        extra_args.extend(["-k", args.keyword])
    
    if args.marker:
        extra_args.extend(["-m", args.marker])
    
    # Handle coverage
    if args.coverage or args.html_coverage:
        extra_args.extend([
            "--cov=oriane_extraction_sdk",
            "--cov-report=term-missing"
        ])
        
        if args.html_coverage:
            extra_args.extend([
                "--cov-report=html:tests/coverage_html"
            ])
    
    # Default to unit tests if no specific test type selected
    if not any([args.unit, args.integration, args.production, args.performance, 
                args.all, args.fast, args.slow, args.custom]):
        print("No test type specified, running unit tests...")
        test_files = ["tests/test_unit_config.py", "tests/test_unit_processors.py"]
        markers = ["unit"]
    
    # Ensure output directory exists
    output_dir = Path("tests/.output")
    output_dir.mkdir(exist_ok=True)
    
    # Set environment variables
    os.environ["PYTHONPATH"] = str(Path(__file__).parent.parent)
    
    # Run tests
    print(f"Running tests with Python {sys.version}")
    print(f"Working directory: {os.getcwd()}")
    print(f"Test files: {test_files}")
    print(f"Markers: {markers}")
    print(f"Extra args: {extra_args}")
    
    return_code = run_pytest(test_files, markers, extra_args)
    
    if return_code == 0:
        print("\n✅ All tests passed!")
    else:
        print(f"\n❌ Tests failed with return code {return_code}")
    
    return return_code

if __name__ == "__main__":
    sys.exit(main())
