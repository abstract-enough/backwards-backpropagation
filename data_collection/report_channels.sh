#!/bin/bash
while :
do
	lines=$(/System/Library/PrivateFrameworks/Apple80211.framework/Versions/Current/Resources/airport -s | cut -f6 -d: -s | cut -f4 -d ' ' | cut -f1 -d, |sort -u -g)
	echo $lines
	
done