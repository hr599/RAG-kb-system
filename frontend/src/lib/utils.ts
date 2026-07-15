import { clsx, type ClassValue } from "clsx";
import { twMerge } from "tailwind-merge";

/** shadcn/ui 惯例：合并 class，Tailwind 冲突取后者。 */
export function cn(...inputs: ClassValue[]) {
  return twMerge(clsx(inputs));
}
