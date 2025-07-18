#!/usr/bin/env python3
"""
Simple script to display the latest performance report
"""

import json
from pathlib import Path

def display_report():
    """Display the latest performance report"""
    reports_dir = Path("performance_reports")
    
    if not reports_dir.exists():
        print("❌ No performance reports found")
        return
    
    # Find the latest JSON report
    json_files = list(reports_dir.glob("*.json"))
    if not json_files:
        print("❌ No JSON reports found")
        return
    
    latest_report = max(json_files, key=lambda f: f.stat().st_mtime)
    
    # Load the report
    with open(latest_report, 'r') as f:
        report = json.load(f)
    
    # Display header
    print("🚀 ORIANE EXTRACTION SDK PERFORMANCE REPORT")
    print("=" * 60)
    print(f"📹 Video: {report['video_file']} ({report['video_size_mb']:.1f} MB)")
    print(f"📅 Date: {report['test_timestamp']}")
    print(f"⏱️  Total Test Time: {report['summary']['total_test_time']:.2f}s")
    print(f"✅ Tests: {report['summary']['successful_tests']}/{report['summary']['tests_run']} successful")
    print()
    
    # Display performance comparison
    print("🏆 PERFORMANCE COMPARISON SUMMARY")
    print("=" * 60)
    
    if not report['summary']['processor_comparison']:
        print("❌ No processor comparisons available")
        return
    
    # Header
    print(f"{'Processor':<20} {'CPU Time':<12} {'GPU Time':<12} {'Speedup':<10} {'Improvement':<12} {'Winner'}")
    print("-" * 80)
    
    # Results
    for processor, comparison in report['summary']['processor_comparison'].items():
        cpu_time = comparison['cpu_time']
        gpu_time = comparison['gpu_time']
        speedup = comparison['speedup']
        improvement = comparison['improvement_percent']
        winner = comparison['winner']
        
        # Add emoji for winner
        winner_emoji = "🚀" if winner == "GPU" else "🖥️"
        
        print(f"{processor:<20} {cpu_time:<12.2f}s {gpu_time:<12.2f}s {speedup:<10.2f}x {improvement:<12.1f}% {winner_emoji} {winner}")
    
    print()
    
    # Display detailed results
    print("📊 DETAILED PROCESSOR RESULTS")
    print("=" * 60)
    
    # Group results by processor
    by_processor = {}
    for result in report['processor_results']:
        processor = result['processor_name']
        if processor not in by_processor:
            by_processor[processor] = []
        by_processor[processor].append(result)
    
    for processor_name, results in by_processor.items():
        print(f"\n🔹 {processor_name}")
        print("-" * 40)
        
        for result in results:
            status = "✅" if result['success'] else "❌"
            frames = f" ({result['frames_processed']} frames)" if result['frames_processed'] > 0 else ""
            
            print(f"  {result['test_type']:<15} {result['execution_time']:<10.2f}s {status}{frames}")
            
            if result['error']:
                print(f"    Error: {result['error']}")
    
    print()
    print("📄 Full Report Files:")
    print(f"  HTML: {latest_report.with_suffix('.html')}")
    print(f"  JSON: {latest_report}")

if __name__ == "__main__":
    display_report()
