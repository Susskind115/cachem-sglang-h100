"""Change indirect source/endpoint metadata under already captured graphs."""

import torch
from probe_fused_factor_suffix import Case,fixture,save


def main():
    pool,parent,source,old,current=fixture(True,torch.float32,layers=1,heads=8)
    for page in parent.pages:
        slot=pool.gate_slot(page)
        pool.factor_g[slot].copy_(-torch.rand_like(pool.factor_g[slot])*.05)
        pool.factor_beta[slot].copy_(torch.sigmoid(torch.randn_like(pool.factor_beta[slot])))
    results=[]
    views={}
    for batch in (4,8):
        bank=torch.cat([source+.01*i for i in range(batch)],dim=0)
        before=bank.clone()
        case=Case(pool,parent,bank,old.conv_weights,old.conv_bias,100,64,batch,"distinct")
        numerical=case.verify(current,views)
        case.to_unique.copy_(case.to_unique.flip(0))
        case.source_rows.copy_(case.source_rows.flip(0))
        case.descriptors.copy_(case.descriptors.flip(0))
        case.prepare_graph.replay()
        case.reference_graph.replay()
        case.fused_graph.replay()
        torch.testing.assert_close(case.final,case.active,rtol=1e-5,atol=1e-6)
        torch.testing.assert_close(case.captured_fused_output,case.reference_output,rtol=1e-5,atol=1e-6)
        torch.testing.assert_close(bank,before,rtol=0,atol=0)
        results.append(dict(batch=batch,before=numerical,
            after_state_error=float((case.final-case.active).abs().max()),
            after_output_error=float((case.captured_fused_output-case.reference_output).abs().max()),
            source_unchanged=True))
    save("metadata_validation.json",dict(status="completed",cases=results,
        prefix_gates="Random negative g and nonconstant FP32 beta",
        scope="Synthetic source banks verify addressing, not semantic cache equivalence between different real prefixes"))
    print(results)


if __name__=="__main__":
    main()
