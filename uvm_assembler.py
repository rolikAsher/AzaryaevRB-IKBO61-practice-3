"""
UVM Assembler (Stage 1)

This single-file CLI assembler reads an assembly program written in a small YAML
language and translates it to an internal intermediate representation and a
binary output (7-byte instructions). In test mode it prints the internal
representation and the resulting 7-byte sequences for each instruction so you
can compare them with the specification test vectors.

Usage
-----
$ python uvm_assembler.py input.yml output.bin        # assemble normally
$ python uvm_assembler.py input.yml output.bin --test # print internal repr

If PyYAML is not installed, install it with:
$ pip install pyyaml

YAML assembly language design (human-readable)
---------------------------------------------
The program file is a YAML sequence (top-level list). Each item is a mapping
with an `op` field (the instruction mnemonic) and operand fields named by the
spec (A, B, C, D). Only operands required by the instruction need to be
present.

Supported mnemonics and required operands (examples):
- load_const: A, B, C
  # load a constant C to memory at address B, opcode A should match spec

- read_mem: A, B, C
  # read from memory[address in C] -> memory[address in B]

- write_mem: A, B, C, D
  # write memory[address B] -> memory[address(D) + C]

- geq: A, B, C, D
  # binary ">=" operation with addressing rules from spec

Example program matching the spec test cases (also included as sample.yml):

- op: load_const
  A: 58
  B: 713
  C: 266

- op: read_mem
  A: 114
  B: 870
  C: 94

- op: write_mem
  A: 18
  B: 167
  C: 796
  D: 84

- op: geq
  A: 17
  B: 547
  C: 86
  D: 817

Instruction bit layouts
-----------------------
All instructions are 7 bytes = 56 bits. Fields occupy the following bit
positions (bit 0 = LSB of first byte, little-endian encoding of the 56-bit
word):

Common patterns used below (shifts when packing):
- A: bits 0..6  (7 bits)    -> shift 0
- B: bits 7..21 (15 bits)   -> shift 7
- C: bits 22..49 (28 bits)  -> shift 22  (used by load_const)

Other instructions reuse different C/D widths according to spec examples:
- write_mem: C bits 22..37 (16 bits) -> shift 22; D bits 38..52 (15 bits) -> shift 38
- geq: C bits 22..36 (15 bits) -> shift 22; D bits 37..51 (15 bits) -> shift 37
- read_mem: C bits 22..36 (15 bits) -> shift 22; B uses bits 7..21 as usual

Implementation notes
--------------------
- The assembler packs integer operand fields into the 56-bit little-endian
  instruction word according to the bit layouts above and writes the 7 bytes
  to the output binary file in the order returned by int.to_bytes(7,'little').

- In `--test` mode the assembler prints for each instruction the internal
  dictionary of field values and the produced bytes in hex (matching the
  specification test encodings).

- The assembler attempts to load PyYAML to parse the input. If not present
  it will show instructions to install it.

Files
-----
- uvm_assembler.py  -- this file
- sample.yml        -- example program created when run with --create-sample

"""

import argparse
import sys
from dataclasses import dataclass, asdict
from typing import List, Dict, Any, Optional

# try to import yaml
try:
    import yaml
except Exception:
    yaml = None


# --- Instruction definitions and packing helpers ---

@dataclass
class Instruction:
    mnemonic: str
    fields: Dict[str,int]
    packed: Optional[bytes] = None


def pack_fields_layout_A_B_C(A:int,B:int,C:int) -> bytes:
    """Layout: A bits0..6 (7), B bits7..21 (15), C bits22..49 (28)."""
    val = (A & ((1<<7)-1)) | ((B & ((1<<15)-1))<<7) | ((C & ((1<<28)-1))<<22)
    return val.to_bytes(7,'little')


def pack_fields_A_B_CsmallC(A:int,B:int,C:int,C_bits:int) -> bytes:
    """Generic helper where C occupies C_bits starting at bit 22."""
    val = (A & ((1<<7)-1)) | ((B & ((1<<15)-1))<<7) | ((C & ((1<<C_bits)-1))<<22)
    return val.to_bytes(7,'little')


def pack_fields_A_B_C_D(A:int,B:int,C:int, D:int, C_bits:int, D_shift:int) -> bytes:
    """Pack A (7), B (15), C (C_bits starting at 22), D (15 bits starting at D_shift).
    D_shift is typically 37 or 38 depending on spec variant.
    """
    val = (A & ((1<<7)-1)) | ((B & ((1<<15)-1))<<7) | ((C & ((1<<C_bits)-1))<<22) | ((D & ((1<<15)-1))<<D_shift)
    return val.to_bytes(7,'little')


SUPPORTED_OPS = {
    'load_const': {'fields': ('A','B','C'), 'packer': lambda f: pack_fields_layout_A_B_C(f['A'],f['B'],f['C'])},
    'read_mem':   {'fields': ('A','B','C'), 'packer': lambda f: pack_fields_A_B_CsmallC(f['A'],f['B'],f['C'], 15)},
    # write_mem: C 16 bits at 22..37, D 15 bits at 38..52
    'write_mem':  {'fields': ('A','B','C','D'), 'packer': lambda f: pack_fields_A_B_C_D(f['A'],f['B'],f['C'],f['D'],16,38)},
    # geq: C 15 bits starting at 22, D 15 bits starting at 37
    'geq':        {'fields': ('A','B','C','D'), 'packer': lambda f: pack_fields_A_B_C_D(f['A'],f['B'],f['C'],f['D'],15,37)},
}


# --- Assembler core ---

def parse_program(yaml_obj:Any) -> List[Instruction]:
    if not isinstance(yaml_obj, list):
        raise ValueError('Program root must be a YAML sequence (list of instructions)')
    instrs: List[Instruction] = []
    for i, item in enumerate(yaml_obj):
        if not isinstance(item, dict):
            raise ValueError(f'Instruction #{i} must be a mapping')
        if 'op' not in item:
            raise ValueError(f'Instruction #{i} missing "op" field')
        op = item['op']
        if op not in SUPPORTED_OPS:
            raise ValueError(f'Unsupported op "{op}" at instruction #{i}')
        fields = {}
        required = SUPPORTED_OPS[op]['fields']
        for f in required:
            if f not in item:
                raise ValueError(f'Instruction #{i} op={op} missing field {f}')
            val = item[f]
            if not isinstance(val, int):
                raise ValueError(f'Field {f} in instruction #{i} must be integer')
            fields[f] = val
        instrs.append(Instruction(mnemonic=op, fields=fields))
    return instrs


def assemble(instrs:List[Instruction]) -> None:
    for instr in instrs:
        packer = SUPPORTED_OPS[instr.mnemonic]['packer']
        instr.packed = packer(instr.fields)


# --- CLI / main ---

def create_sample_yaml(path:str) -> None:
    sample = [
        {'op':'load_const','A':58,'B':713,'C':266},
        {'op':'read_mem','A':114,'B':870,'C':94},
        {'op':'write_mem','A':18,'B':167,'C':796,'D':84},
        {'op':'geq','A':17,'B':547,'C':86,'D':817},
    ]
    if yaml is None:
        print('PyYAML not available; writing a plain YAML-like file (it is valid YAML).')
    with open(path,'w',encoding='utf-8') as f:
        if yaml:
            yaml.dump(sample, f, sort_keys=False)
        else:
            # produce simple YAML manually
            for item in sample:
                f.write('- op: ' + item['op'] + '\n')
                for k,v in item.items():
                    if k=='op':
                        continue
                    f.write(f'  {k}: {v}\n')
                f.write('\n')
    print(f'Sample YAML written to {path}')


def main(argv=None):
    p = argparse.ArgumentParser(description='UVM assembler (stage 1)')
    p.add_argument('input', help='path to input YAML program')
    p.add_argument('output', help='path to output binary file (7-byte instructions)')
    p.add_argument('--test', action='store_true', help='testing mode: print internal representation')
    p.add_argument('--create-sample', action='store_true', help='create sample YAML program and exit')
    args = p.parse_args(argv)

    if args.create_sample:
        create_sample_yaml(args.input)
        return

    if yaml is None:
        print('Error: PyYAML package not found. Install it with `pip install pyyaml` and retry.', file=sys.stderr)
        sys.exit(2)

    with open(args.input,'r',encoding='utf-8') as f:
        data = yaml.safe_load(f)

    instrs = parse_program(data)
    assemble(instrs)

    # write binary
    with open(args.output,'wb') as fout:
        for instr in instrs:
            fout.write(instr.packed)

    if args.test:
        print('\n--- Internal representation and bytes (test mode) ---')
        for i, instr in enumerate(instrs):
            fields = instr.fields
            # print fields in A,B,C,D order when present
            items = []
            for name in ('A','B','C','D'):
                if name in fields:
                    items.append(f"{name}={fields[name]}")
            b_hex = ', '.join(f'0x{b:02X}' for b in instr.packed)
            print(f'Instr #{i}: op={instr.mnemonic} | ' + ' '.join(items))
            print('Bytes: ' + b_hex)
            print()

    print(f'Assembled {len(instrs)} instructions to {args.output}')


if __name__ == '__main__':
    main()
"""
# Создать пример программы
python uvm_assembler.py sample.yml out.bin --create-sample

#pip install pyyaml

# Ассемблировать программу
python uvm_assembler.py sample.yml program.bin

# Ассемблировать в режиме тестирования
python uvm_assembler.py sample.yml program.bin --test

# Справка
python uvm_assembler.py -h
"""