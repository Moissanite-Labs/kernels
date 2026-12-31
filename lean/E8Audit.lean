/-
SPDX-License-Identifier: Apache-2.0
Standalone verification tool. No library module imports Lean or this file.
Inspect compiled proofs after beta reduction and inlining local lets/haves.
This checks syntactic use of Prop binders, not logical independence.
-/
import Lean.Meta.Transform
import Lean.Util.CollectAxioms

open Lean Lean.Meta

-- Count compiler-generated defining equations separately, but audit both.
private def equation (env : Environment) (name : Name) : Bool :=
  match name with
  | .str parent suffix => suffix.startsWith "eq_" && (env.find? parent).any (·.isDefinition)
  | _ => false

private def audit (modules : Array Name) : MetaM Unit := do
  let env ← getEnv
  let mut total := 0
  let mut checked := 0
  let mut failures := 0
  for moduleName in modules do
    let some idx := env.getModuleIdx? moduleName
      | throwError "missing module {moduleName}"
    let mut count := 0
    let mut equations := 0
    for info in env.header.moduleData[idx.toNat]!.constants do
      let name := info.name
      if info.isAxiom then throwError "declared axiom {name}"
      unless (`E8Gemv).isPrefixOf name && !name.isInternal do continue
      unless info.isTheorem do continue
      if equation env name then equations := equations + 1 else count := count + 1
      let axioms ← collectAxioms name
      unless axioms.isEmpty do
        IO.eprintln s!"{name} uses {axioms}"
        failures := failures + 1
      let some term := info.value? true | throwError "missing proof for {name}"
      let (props, dead) ← forallTelescope info.type fun xs _ => do
        let proof ← zetaReduce (term.beta xs)
        let mut props := 0
        let mut dead := 0
        for x in xs do
          let id := x.fvarId!
          if ← isProp (← id.getType) then
            props := props + 1
            unless proof.containsFVar id do
              IO.eprintln s!"{name} ignores {← id.getUserName}"
              dead := dead + 1
        return (props, dead)
      checked := checked + props
      failures := failures + dead
    if count == 0 then throwError "no E8Gemv theorems in {moduleName}"
    IO.println s!"{moduleName}: {count} theorems + {equations} equations"
    total := total + count
  if failures != 0 then throwError "{failures} audit failures"
  IO.println s!"{total} theorems, [] axioms, {checked} Prop binders, 0 unused"

def main (args : List String) : IO Unit := do
  initSearchPath (← findSysroot)
  let modules := if args.isEmpty then
    #[`E8Gemv.Arithmetic, `E8Gemv.Packing, `E8Gemv.Shuffle, `E8Gemv.Dot, `E8Gemv.Sparse, `E8Gemv]
  else args.toArray.map String.toName
  let env ← importModules (modules.map fun m => { module := m }) {}
  let ctx : Core.Context := { fileName := "E8Audit.lean", fileMap := default }
  discard <| (audit modules).run'.toIO ctx { env := env }
