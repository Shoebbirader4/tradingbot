# Safety Checklist for Live Trading

This checklist must be completed before moving from paper trading to live trading with real funds.

## Pre-Live Trading Checklist

### 1. Environment Setup
- [ ] All API keys are stored in environment variables (never hardcoded)
- [ ] `.env` file is properly configured and not committed to version control
- [ ] Exchange API keys have appropriate permissions (trading, but not withdrawal)
- [ ] API keys are for the correct exchange environment (not testnet)
- [ ] Firewall rules are configured to restrict access to trading system

### 2. Configuration Validation
- [ ] `EXCHANGE_TESTNET=false` in production environment
- [ ] Risk parameters are conservative for initial live trading:
  - [ ] `RISK_PER_TRADE <= 0.01` (1% or less)
  - [ ] `MAX_DRAWDOWN <= 0.05` (5% or less initially)
  - [ ] `MAX_POSITIONS <= 2` (limited concurrent positions)
- [ ] Stop-loss and take-profit multipliers are reasonable
- [ ] Transaction costs and slippage estimates are realistic

### 3. Model Validation
- [ ] Model has been thoroughly backtested on out-of-sample data
- [ ] Walk-forward validation shows consistent performance
- [ ] Model performance metrics are acceptable:
  - [ ] Sharpe ratio > 1.0
  - [ ] Maximum drawdown < 10%
  - [ ] Win rate > 45%
  - [ ] Profit factor > 1.2
- [ ] Model has been tested on recent market data
- [ ] Feature engineering pipeline is robust to missing data

### 4. Risk Management
- [ ] Kill-switch thresholds are properly configured
- [ ] Risk manager has been tested with various scenarios
- [ ] Position sizing algorithm is working correctly
- [ ] Stop-loss and take-profit orders are being placed
- [ ] Maximum exposure limits are enforced
- [ ] Daily loss limits are configured and tested

### 5. System Reliability
- [ ] System has run stable in paper trading for at least 1 week
- [ ] No memory leaks or performance degradation observed
- [ ] Error handling has been tested with network outages
- [ ] Logging is comprehensive and properly configured
- [ ] Monitoring and alerting systems are operational
- [ ] Backup and recovery procedures are in place

### 6. Monitoring Setup
- [ ] Prometheus metrics are being collected
- [ ] Grafana dashboards are configured
- [ ] Alert rules are set up for:
  - [ ] System downtime
  - [ ] High drawdown
  - [ ] API errors
  - [ ] Unusual trading activity
- [ ] Email/SMS notifications are configured
- [ ] Log aggregation is working

### 7. Testing and Validation
- [ ] All unit tests pass
- [ ] Integration tests pass
- [ ] Paper trading results match expectations
- [ ] Manual testing of emergency procedures completed
- [ ] Kill-switch activation tested
- [ ] Order placement and cancellation tested

### 8. Documentation and Procedures
- [ ] Trading strategy is documented
- [ ] Emergency procedures are documented
- [ ] Contact information for support is available
- [ ] Incident response plan is in place
- [ ] Regular review schedule is established

## Live Trading Startup Procedure

### Phase 1: Minimal Live Testing (First 24 hours)
1. Start with very small position sizes (10% of normal)
2. Monitor system continuously
3. Verify all orders are placed correctly
4. Check that risk management is working
5. Validate P&L calculations

### Phase 2: Gradual Scale-Up (Days 2-7)
1. Gradually increase position sizes if Phase 1 successful
2. Monitor performance metrics daily
3. Compare live results to paper trading
4. Adjust risk parameters if needed
5. Document any issues or anomalies

### Phase 3: Full Operation (Week 2+)
1. Scale to full position sizes only after successful Phase 2
2. Implement regular performance reviews
3. Monitor for model drift
4. Maintain detailed trading logs
5. Regular system health checks

## Emergency Procedures

### Immediate Actions if Problems Occur
1. **Activate Kill-Switch**: Stop all trading immediately
2. **Close Positions**: Manually close all open positions
3. **Cancel Orders**: Cancel all pending orders
4. **Document Issue**: Record what happened and when
5. **Investigate**: Determine root cause before resuming

### Emergency Contacts
- System Administrator: [Your Contact]
- Risk Manager: [Your Contact]
- Exchange Support: [Exchange Contact]
- Technical Support: [Your Contact]

## Regular Maintenance

### Daily Tasks
- [ ] Review overnight trading activity
- [ ] Check system health metrics
- [ ] Verify P&L calculations
- [ ] Monitor risk metrics
- [ ] Check for any alerts or errors

### Weekly Tasks
- [ ] Review trading performance
- [ ] Analyze model predictions vs outcomes
- [ ] Check system resource usage
- [ ] Review and update risk parameters
- [ ] Backup trading data and logs

### Monthly Tasks
- [ ] Comprehensive performance review
- [ ] Model retraining if needed
- [ ] System security audit
- [ ] Update documentation
- [ ] Review and test emergency procedures

## Warning Signs to Watch For

### System Issues
- Unusual latency in order execution
- Frequent API errors or timeouts
- Memory or CPU usage spikes
- Inconsistent P&L calculations
- Missing or delayed data feeds

### Trading Issues
- Drawdown exceeding normal ranges
- Win rate significantly below backtest
- Unusual trading frequency
- Large slippage on orders
- Model predictions becoming less accurate

### Risk Management Issues
- Risk limits not being enforced
- Stop-losses not triggering
- Position sizes larger than expected
- Exposure limits being exceeded
- Kill-switch not activating when it should

## Final Verification

Before going live, ensure:
- [ ] This entire checklist has been completed
- [ ] All team members have reviewed and approved
- [ ] Emergency procedures have been tested
- [ ] Monitoring systems are operational
- [ ] You are prepared to monitor the system closely for the first 48 hours

**Remember: It's better to be overly cautious than to lose money due to inadequate preparation.**

---

**Date Completed**: _______________
**Completed By**: _______________
**Reviewed By**: _______________
**Approved for Live Trading**: _______________